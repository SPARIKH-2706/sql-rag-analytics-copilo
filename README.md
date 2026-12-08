# 📊 Hybrid SQL + Document RAG Analytics Copilot

[![Live App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://sql-rag-analytics-copilo-ijunuazdybg6wympappolcw.streamlit.app)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain LCEL](https://img.shields.io/badge/LangChain-Pure%20LCEL-1C3C3C?logo=langchain&logoColor=white)](https://python.langchain.com/)
[![Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![Pinecone](https://img.shields.io/badge/Vector%20DB-Pinecone-000000)](https://www.pinecone.io/)

An AI analytics workspace built with **pure LangChain Expression Language (LCEL)**, **Google Gemini**, **SQLite**, and **Pinecone**. Upload structured spreadsheets (CSV/Excel) alongside unstructured business documents (PDF/TXT) and query both through a single conversational interface with automated Plotly visualizations, read-only SQL verification, and live telemetry.

🌐 **Live Demo:** [sql-rag-analytics-copilo.streamlit.app](https://sql-rag-analytics-copilo-ijunuazdybg6wympappolcw.streamlit.app)

---

## ✨ Key Features

- 🔀 **Intelligent Hybrid Routing (`sql` | `rag` | `hybrid`):** Automatically classifies questions and routes them to the SQLite analytics pipeline, the Pinecone document retriever, or a combined hybrid synthesis pipeline.
- 🛡️ **Read-Only SQL Guardrails:** Converts uploaded CSV/Excel files into session-scoped SQLite tables, blocks destructive SQL operations before execution, and displays the verified query inside an expandable inspector.
- 📄 **Session-Isolated Document RAG:** Parses uploaded PDF and TXT files, generates embeddings with Google Generative AI, and indexes them into per-session Pinecone namespaces with source attribution.
- 📈 **Automated Plotly Visualizations:** Uses Pydantic structured output schemas to extract chart types (`bar`, `line`, `pie`), axis labels, and numerical series directly from results for instant interactive charts.
- 🧠 **Conversational Memory & Observability:** Maintains multi-turn context via `InMemoryChatMessageHistory` and tracks route, latency, and token usage per query with a custom LangChain callback handler.
- 🎨 **Compact Dark/Light Workspace UI:** Replaces bulky sidebars with top-bar popover uploaders (`🗄️ + SQL Data`, `📄 + RAG Docs`), live ingestion status pills, and a Dark/Light theme toggle synced with Plotly templates.

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| 🖥️ **Frontend & UI** | Streamlit, Custom CSS (Syne & Plus Jakarta Sans), Plotly Express |
| ⛓️ **Orchestration** | LangChain (Pure LCEL), Pydantic Structured Schemas |
| 🤖 **LLM & Embeddings** | Google Gemini (`langchain-google-genai`) |
| 🗄️ **Structured Data** | SQLite, Pandas, OpenPyXL |
| 🌲 **Vector Retrieval** | Pinecone, Session-Scoped Namespaces |
| ☁️ **Deployment** | Streamlit Community Cloud (Python 3.12) |

---

## 📁 Project Structure

```text
sql-rag-analytics-copilo/
├── app.py                  # Streamlit UI, popover uploaders, dark/light theme, Plotly renderer
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes .env, .venv, __pycache__, and temporary SQLite files
└── src/
    ├── __init__.py
    ├── chain.py            # Pure LCEL routing, SQL/RAG/Hybrid pipelines, and session memory
    ├── db_manager.py       # CSV/Excel ingestion into temporary session-scoped SQLite databases
    ├── rag_manager.py      # PDF/TXT chunking, embedding, and Pinecone indexing/retrieval
    ├── guardrails.py       # Read-only SQL validation and safety checks
    ├── schemas.py          # Pydantic schemas for structured analytics & chart outputs
    └── callbacks.py        # Custom LangChain callback handler for latency and token telemetry
```

---

## 🚀 Local Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/SPARIKH-2706/sql-rag-analytics-copilo.git](https://github.com/SPARIKH-2706/sql-rag-analytics-copilo.git)
cd sql-rag-analytics-copilo
```

### 2. Create & Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the project root:
```env
GOOGLE_API_KEY="your_google_api_key"
PINECONE_API_KEY="your_pinecone_api_key"
PINECONE_INDEX_NAME="sql-rag-analytics-index"
```

### 5. Launch the App
```bash
streamlit run app.py
```

---

## ☁️ Streamlit Community Cloud Deployment

1. Connect the repository in [share.streamlit.io](https://share.streamlit.io) with **Main file path** set to `app.py`.
2. Open **Advanced settings**, select **Python 3.12**, and paste your **Secrets** in TOML format:
   ```toml
   GOOGLE_API_KEY = "your_google_api_key"
   PINECONE_API_KEY = "your_pinecone_api_key"
   PINECONE_INDEX_NAME = "sql-rag-analytics-index"
   ```
3. Click **Deploy** — `app.py` automatically syncs `st.secrets` into environment variables at startup.

---

## 💡 Example Prompts

- 🗄️ **SQL Analytics:** *"What are the top 5 best-selling products by completed revenue?"*
- 📑 **Document RAG:** *"Summarize the return policy and Q4 fulfillment risks from the uploaded report."*
- ⚡ **Hybrid Query:** *"Compare our top-selling product categories against the strategic priorities mentioned in the quarterly memo."*
