import os
import uuid
import tempfile
from typing import List
from pinecone import Pinecone, ServerlessSpec
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def _get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


def _get_pinecone_index():
    """Connects to the Pinecone index, creating it if it doesn't exist."""
    index_name = os.getenv("PINECONE_INDEX_NAME", "sql-rag-analytics-index")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if index_name not in existing_indexes:
        pc.create_index(
            name=index_name,
            dimension=768,  # Matches Google text-embedding-004
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(index_name)


def ingest_documents_to_pinecone(uploaded_files, session_id: str) -> int:
    """
    Loads uploaded PDF/TXT files, splits them into chunks, embeds them,
    and upserts them into Pinecone under a session-isolated namespace.
    """
    index = _get_pinecone_index()
    embeddings = _get_embeddings()
    all_docs = []

    for uploaded_file in uploaded_files:
        suffix = os.path.splitext(uploaded_file.name)[1].lower()

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(tmp_path)
            elif suffix == ".txt":
                loader = TextLoader(tmp_path, encoding="utf-8")
            else:
                raise ValueError(f"Unsupported document type: {uploaded_file.name}")

            docs = loader.load()
            for doc in docs:
                doc.metadata["source_file"] = uploaded_file.name
            all_docs.extend(docs)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)

    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts, output_dimensionality=768)

    # Upsert in batches of 100
    records = []
    for chunk, vec in zip(chunks, vectors):
        records.append({
            "id": str(uuid.uuid4()),
            "values": vec,
            "metadata": {
                "text": chunk.page_content,
                "source_file": chunk.metadata.get("source_file", "unknown"),
                "page": int(chunk.metadata.get("page", 0)),
            },
        })

    for i in range(0, len(records), 100):
        index.upsert(vectors=records[i : i + 100], namespace=session_id)

    return len(chunks)


class PineconeSessionRetriever(BaseRetriever):
    """Custom LangChain BaseRetriever scoped to a user's Pinecone namespace."""
    session_id: str
    k: int = 4

    def _get_relevant_documents(self, query: str) -> List[Document]:
        index = _get_pinecone_index()
        query_vector = _get_embeddings().embed_query(query, output_dimensionality=768)

        results = index.query(
            vector=query_vector,
            top_k=self.k,
            include_metadata=True,
            namespace=self.session_id,
        )

        docs = []
        for match in results.get("matches", []):
            meta = match.get("metadata", {})
            docs.append(
                Document(
                    page_content=meta.get("text", ""),
                    metadata={
                        "source_file": meta.get("source_file", "unknown"),
                        "page": meta.get("page", 0),
                        "score": round(match.get("score", 0.0), 3),
                    },
                )
            )
        return docs


def get_pinecone_retriever(session_id: str, k: int = 4) -> BaseRetriever:
    """Returns a LangChain Retriever scoped strictly to the current user's namespace."""
    return PineconeSessionRetriever(session_id=session_id, k=k)
