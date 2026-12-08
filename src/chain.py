import os
from typing import Optional
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnableParallel
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI

from src.schemas import RouteDecision, SQLPlan, AnalyticsResponse
from src.db_manager import get_sql_database
from src.rag_manager import get_pinecone_retriever
from src.guardrails import sql_guardrail_runnable

# In-memory session store for RunnableWithMessageHistory
_session_store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = InMemoryChatMessageHistory()
    return _session_store[session_id]


def _get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


def _format_docs(docs) -> str:
    formatted = []
    for doc in docs:
        src = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page", 0) + 1
        formatted.append(f"\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def build_analytics_chain(
    session_id: str,
    db_path: Optional[str] = None,
    has_docs: bool = False,
):
    """Builds the pure LCEL pipeline with routing, guardrails, and session memory."""
    llm = _get_llm()
    db = get_sql_database(db_path) if db_path and os.path.exists(db_path) else None
    retriever = get_pinecone_retriever(session_id, k=4) if has_docs else None

    # --- 1. SQL Sub-Chain ---
    sql_plan_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert SQLite data analyst. Given the database schema below, "
            "write a single read-only SELECT query to answer the user's question.\n\n"
            "Schema:\n{schema}",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    sql_synthesis_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a business analyst. Summarize the SQL query results clearly in plain English. "
            "If the data is suitable for a chart, populate labels and numeric values accurately.",
        ),
        (
            "human",
            "Question: {question}\nSQL Query: {sql_query}\nRaw SQL Result: {sql_result}",
        ),
    ])

    def run_sql_pipeline(inputs: dict) -> dict:
        schema = db.get_table_info()
        plan_chain = sql_plan_prompt | llm.with_structured_output(SQLPlan)
        plan: SQLPlan = plan_chain.invoke({
            "schema": schema,
            "chat_history": inputs.get("chat_history", []),
            "question": inputs["question"],
        })

        # Deterministic read-only guardrail (RunnableLambda)
        safe_sql = sql_guardrail_runnable.invoke(plan.sql_query)
        raw_result = db.run(safe_sql)

        synth_chain = sql_synthesis_prompt | llm.with_structured_output(AnalyticsResponse)
        analytics: AnalyticsResponse = synth_chain.invoke({
            "question": inputs["question"],
            "sql_query": safe_sql,
            "sql_result": raw_result,
        })

        return {
            "route": "sql",
            "summary": analytics.summary,
            "sql_query": safe_sql,
            "chart_type": plan.chart_type,
            "chart_title": analytics.chart_title or inputs["question"],
            "x_label": plan.x_label,
            "y_label": plan.y_label,
            "labels": analytics.labels,
            "values": analytics.values,
            "sources": [],
        }

    # --- 2. RAG Sub-Chain ---
    rag_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer the user's question strictly using the retrieved document context below. "
            "Cite the source file and page number inline. If the answer is not in the context, say so.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    def run_rag_pipeline(inputs: dict) -> dict:
        docs = retriever.invoke(inputs["question"])
        context = _format_docs(docs)
        answer = (rag_prompt | llm | StrOutputParser()).invoke({
            "context": context,
            "chat_history": inputs.get("chat_history", []),
            "question": inputs["question"],
        })
        sources = [
            f"{d.metadata.get('source_file', 'doc')} (Page {d.metadata.get('page', 0) + 1})"
            for d in docs
        ]
        return {
            "route": "rag",
            "summary": answer,
            "sql_query": None,
            "chart_type": "none",
            "chart_title": None,
            "x_label": None,
            "y_label": None,
            "labels": [],
            "values": [],
            "sources": list(dict.fromkeys(sources)),
        }

    # --- 3. Hybrid Sub-Chain (RunnableParallel) ---
    hybrid_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Combine the exact SQL data insights and the retrieved document context "
            "into one cohesive, executive-ready answer.",
        ),
        (
            "human",
            "Question: {question}\n\nSQL Findings:\n{sql_summary}\n\nDocument Findings:\n{rag_summary}",
        ),
    ])

    def run_hybrid_pipeline(inputs: dict) -> dict:
        parallel = RunnableParallel(
            sql_out=RunnableLambda(run_sql_pipeline),
            rag_out=RunnableLambda(run_rag_pipeline),
        )
        both = parallel.invoke(inputs)
        merged_summary = (hybrid_prompt | llm | StrOutputParser()).invoke({
            "question": inputs["question"],
            "sql_summary": both["sql_out"]["summary"],
            "rag_summary": both["rag_out"]["summary"],
        })
        result = both["sql_out"]
        result["route"] = "hybrid"
        result["summary"] = merged_summary
        result["sources"] = both["rag_out"]["sources"]
        return result

    # --- 4. Router (RunnableBranch) ---
    router_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Route the user's question:\n"
            "- 'sql': questions about numbers, totals, rankings, or trends in uploaded tables.\n"
            "- 'rag': questions about text, policies, explanations, or details in uploaded PDFs/TXT.\n"
            "- 'hybrid': questions that need BOTH table numbers AND document explanations.",
        ),
        ("human", "{question}"),
    ])

    def decide_route(inputs: dict) -> dict:
        if db and not retriever:
            route = "sql"
        elif retriever and not db:
            route = "rag"
        else:
            decision: RouteDecision = (
                router_prompt | llm.with_structured_output(RouteDecision)
            ).invoke({"question": inputs["question"]})
            route = decision.route
        return {**inputs, "route": route}

    branch = RunnableBranch(
        (lambda x: x["route"] == "sql", RunnableLambda(run_sql_pipeline)),
        (lambda x: x["route"] == "rag", RunnableLambda(run_rag_pipeline)),
        RunnableLambda(run_hybrid_pipeline),
    )

    full_chain = RunnableLambda(decide_route) | branch

    # Wrap with persistent multi-turn conversation memory
    return RunnableWithMessageHistory(
        full_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
        output_messages_key="summary",
    )
