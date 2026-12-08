import os
import uuid
import tempfile
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.db_manager import load_uploaded_files_to_sqlite, get_sql_database
from src.rag_manager import ingest_documents_to_pinecone, get_pinecone_retriever
from src.chain import build_analytics_chain
from src.callbacks import TelemetryCallbackHandler

load_dotenv()
try:
    for k in ('GOOGLE_API_KEY', 'PINECONE_API_KEY', 'PINECONE_INDEX_NAME'):
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = str(st.secrets[k])
except Exception:
    pass

st.set_page_config(
    page_title="Hybrid SQL + Document RAG Copilot",
    page_icon="ðŸ“Š",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Session State ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "db_path" not in st.session_state:
    st.session_state.db_path = os.path.join(
        tempfile.gettempdir(), f"analytics_{st.session_state.session_id}.db"
    )
if "active_tables" not in st.session_state:
    st.session_state.active_tables = []
if "rag_indexed" not in st.session_state:
    st.session_state.rag_indexed = False
if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

is_dark = st.session_state.dark_mode

# --- Theme Palette ---
if is_dark:
    bg = "#0B0F19"
    surface = "#131A2A"
    surface_alt = "#1B253B"
    border = "#26334D"
    text = "#F1F5F9"
    muted = "#94A3B8"
    accent = "#6366F1"
    accent_hover = "#4F46E5"
    title_grad = "linear-gradient(90deg, #60A5FA 0%, #A78BFA 50%, #F472B6 100%)"
    plotly_template = "plotly_dark"
else:
    bg = "#F8FAFC"
    surface = "#FFFFFF"
    surface_alt = "#F1F5F9"
    border = "#E2E8F0"
    text = "#0F172A"
    muted = "#64748B"
    accent = "#4F46E5"
    accent_hover = "#4338CA"
    title_grad = "linear-gradient(90deg, #2563EB 0%, #7C3AED 55%, #DB2777 100%)"
    plotly_template = "plotly_white"

# --- Custom CSS (Fixes all Dark/Light Mode Elements) ---
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Syne:wght@700;800&display=swap');

        /* Hide sidebar & default header background */
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none !important; }}
        header[data-testid="stHeader"] {{ background: transparent !important; }}

        /* Main background & font */
        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: {bg} !important;
            color: {text} !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
        }}
        .block-container {{
            padding-top: 1.2rem !important;
            padding-bottom: 5rem !important;
            max-width: 1120px !important;
        }}

        /* Stylish Gradient Title */
        .hero-title {{
            font-family: 'Syne', sans-serif !important;
            font-size: 2.15rem !important;
            font-weight: 800 !important;
            letter-spacing: -0.03em;
            background: {title_grad};
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 !important;
            line-height: 1.15 !important;
        }}
        .status-bar {{
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            margin-top: 6px;
            margin-bottom: 14px;
        }}
        .pill {{
            font-size: 0.78rem;
            font-weight: 500;
            padding: 4px 10px;
            border-radius: 999px;
            background-color: {surface};
            border: 1px solid {border};
            color: {muted};
        }}
        .pill-active {{
            color: {text};
            border-color: {accent};
        }}

        /* Buttons & Popovers */
        .stButton > button, [data-testid="stPopover"] > button {{
            background-color: {surface} !important;
            color: {text} !important;
            border: 1px solid {border} !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            transition: all 0.15s ease;
        }}
        .stButton > button:hover, [data-testid="stPopover"] > button:hover {{
            border-color: {accent} !important;
            background-color: {surface_alt} !important;
        }}
        .stButton > button[kind="primary"] {{
            background-color: {accent} !important;
            color: #FFFFFF !important;
            border: none !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: {accent_hover} !important;
        }}

        /* Popover Body & File Uploader */
        [data-testid="stPopoverBody"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            border-radius: 14px !important;
            color: {text} !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {surface_alt} !important;
            border: 1px dashed {border} !important;
            border-radius: 10px !important;
            padding: 0.6rem !important;
        }}
        [data-testid="stFileUploaderDropzone"] * {{
            color: {text} !important;
        }}

        /* Bottom Chat Input Container (Removes White Bar) */
        [data-testid="stBottom"], [data-testid="stBottom"] > div {{
            background-color: {bg} !important;
        }}
        [data-testid="stChatInput"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            border-radius: 14px !important;
        }}
        [data-testid="stChatInput"] textarea {{
            background-color: transparent !important;
            color: {text} !important;
        }}
        [data-testid="stChatInput"] textarea::placeholder {{
            color: {muted} !important;
        }}

        /* Chat Messages & Expanders */
        [data-testid="stChatMessage"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            border-radius: 14px !important;
            padding: 0.9rem 1.1rem !important;
            margin-bottom: 0.7rem !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {surface_alt} !important;
            border: 1px solid {border} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary span {{
            color: {text} !important;
            font-size: 0.85rem !important;
        }}

        /* Alerts & General Text */
        [data-testid="stAlert"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            color: {text} !important;
            border-radius: 10px !important;
        }}
        .stMarkdown, p, li, label {{
            color: {text} !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Compact Top Header & Toolbar ---
col_title, col_sql, col_rag, col_theme = st.columns([5.2, 1.5, 1.5, 1.3], vertical_alignment="center")

with col_title:
    st.markdown('<h1 class="hero-title">Hybrid SQL + Document RAG</h1>', unsafe_allow_html=True)

with col_sql:
    with st.popover("ðŸ—„ï¸ + SQL Data", use_container_width=True):
        tabular_files = st.file_uploader(
            "CSV or Excel",
            type=["csv", "xlsx", "xls"],
            accept_multiple_files=True,
            key="sql_uploader",
        )
        if st.button("Load to SQLite", use_container_width=True, type="primary"):
            if tabular_files:
                with st.spinner("Loading..."):
                    tables = load_uploaded_files_to_sqlite(tabular_files, st.session_state.db_path)
                    st.session_state.active_tables = tables
                st.success(f"Loaded {len(tables)} table(s)!")
            else:
                st.warning("Upload a CSV or Excel file first.")

with col_rag:
    with st.popover("ðŸ“„ + RAG Docs", use_container_width=True):
        doc_files = st.file_uploader(
            "PDF or TXT",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="rag_uploader",
        )
        if st.button("Index to Pinecone", use_container_width=True, type="primary"):
            if doc_files:
                with st.spinner("Indexing..."):
                    chunks = ingest_documents_to_pinecone(doc_files, st.session_state.session_id)
                    st.session_state.rag_indexed = True
                    st.session_state.indexed_docs = [f.name for f in doc_files]
                st.success(f"Indexed {chunks} chunks!")
            else:
                st.warning("Upload a PDF or TXT file first.")

with col_theme:
    new_dark = st.toggle("ðŸŒ™" if is_dark else "â˜€ï¸", value=is_dark, help="Toggle Dark / Light Mode")
    if new_dark != is_dark:
        st.session_state.dark_mode = new_dark
        st.rerun()

# --- Compact Status Pills ---
sql_pill = (
    f'<span class="pill pill-active">ðŸ—„ï¸ SQL: {len(st.session_state.active_tables)} table(s) ready</span>'
    if st.session_state.active_tables
    else '<span class="pill">ðŸ—„ï¸ SQL: No tables loaded</span>'
)
rag_pill = (
    f'<span class="pill pill-active">ðŸ“„ RAG: {len(st.session_state.indexed_docs)} doc(s) indexed</span>'
    if st.session_state.rag_indexed
    else '<span class="pill">ðŸ“„ RAG: No docs indexed</span>'
)
st.markdown(f'<div class="status-bar">{sql_pill}{rag_pill}</div>', unsafe_allow_html=True)


# --- Helper to Render Plotly Charts ---
def render_chart(chart_type, title, labels, values, x_label, y_label):
    if not labels or not values or chart_type == "none":
        return
    df = pd.DataFrame({x_label or "Category": labels, y_label or "Value": values})
    if chart_type == "bar":
        fig = px.bar(df, x=df.columns[0], y=df.columns[1], title=title, template=plotly_template)
    elif chart_type == "line":
        fig = px.line(df, x=df.columns[0], y=df.columns[1], title=title, markers=True, template=plotly_template)
    elif chart_type == "pie":
        fig = px.pie(df, names=df.columns[0], values=df.columns[1], title=title, template=plotly_template)
    else:
        return
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


# --- Render Chat History ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("chart"):
            c = msg["chart"]
            render_chart(c["type"], c["title"], c["labels"], c["values"], c["x"], c["y"])
        if msg.get("sql"):
            with st.expander("ðŸ” Verified Read-Only SQL"):
                st.code(msg["sql"], language="sql")
        if msg.get("sources"):
            with st.expander("ðŸ“„ Retrieved Document Sources"):
                st.markdown(msg["sources"])
        if msg.get("meta"):
            st.caption(msg["meta"])


# --- Chat Input & Execution ---
if prompt := st.chat_input("Ask a question about your SQL tables or uploaded documents..."):
    if not st.session_state.active_tables and not st.session_state.rag_indexed:
        st.warning("Click **ðŸ—„ï¸ + SQL Data** or **ðŸ“„ + RAG Docs** at the top right to upload data first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing your data..."):
            try:
                sql_db = (
                    get_sql_database(st.session_state.db_path)
                    if st.session_state.active_tables
                    else None
                )
                retriever = (
                    get_pinecone_retriever(st.session_state.session_id)
                    if st.session_state.rag_indexed
                    else None
                )

                chain = build_analytics_chain(session_id=st.session_state.session_id, db_path=st.session_state.db_path if st.session_state.active_tables else None, has_docs=st.session_state.rag_indexed)
                telemetry = TelemetryCallbackHandler()

                result = chain.invoke(
                    {"question": prompt},
                    config={
                        "configurable": {"session_id": st.session_state.session_id},
                        "callbacks": [telemetry],
                    },
                )

                from types import SimpleNamespace; analytics = SimpleNamespace(summary=result.get("summary", str(result)), labels=result.get("labels"), values=result.get("values"), chart_title=result.get("chart_title"))
                summary = analytics.summary if analytics else str(result)
                st.markdown(summary)

                chart_payload = None
                if analytics and analytics.labels and analytics.values:
                    chart_type = result.get("chart_type", "bar")
                    chart_payload = {
                        "type": chart_type,
                        "title": analytics.chart_title or "Analytics Visualization",
                        "labels": analytics.labels,
                        "values": analytics.values,
                        "x": result.get("x_label"),
                        "y": result.get("y_label"),
                    }
                    render_chart(
                        chart_payload["type"],
                        chart_payload["title"],
                        chart_payload["labels"],
                        chart_payload["values"],
                        chart_payload["x"],
                        chart_payload["y"],
                    )

                sql_query = result.get("sql_query")
                if sql_query:
                    with st.expander("ðŸ” Verified Read-Only SQL"):
                        st.code(sql_query, language="sql")

                sources = result.get("sources")
                if sources:
                    with st.expander("ðŸ“„ Retrieved Document Sources"):
                        st.markdown(sources)

                metrics = telemetry.get_metrics()
                route = result.get("route", "unknown")
                meta_text = (
                    f"Route: `{route}` â€¢ Latency: `{metrics['latency_sec']}s` â€¢ "
                    f"Tokens: `{metrics['total_tokens']}`"
                )
                st.caption(meta_text)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": summary,
                        "chart": chart_payload,
                        "sql": sql_query,
                        "sources": sources,
                        "meta": meta_text,
                    }
                )
            except Exception as e:
                st.error(f"Error: {e}")




