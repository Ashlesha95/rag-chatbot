<div align="center">

# 📄 DocChat — RAG Chatbot for Your Documents

### Chat with your PDFs using a fully local, chapter-aware RAG pipeline

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.2-1C3C3C?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6B35?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-LLM-F55036?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=flat-square&logo=fastapi&logoColor=white)

Upload a PDF and ask questions about it — with persistent chat history, chapter-aware retrieval, and a multi-query search strategy for accurate answers.

</div>

---

## ✨ Features

- **Chapter-aware ingestion** — automatically detects and tags chapters/prologue/epilogue during indexing for targeted retrieval
- **Smart multi-query RAG** — LLM generates multiple search queries per question for better context coverage
- **Persistent chat history** — each PDF gets its own chat sessions, saved to disk as JSON
- **Multiple chat sessions** — create, switch between, and delete chat sessions per document
- **Map-reduce summarization** — chapter summaries use batched map-reduce for accurate long-form answers
- **Streamlit UI** — clean sidebar with document + chat management
- **FastAPI backend** — REST API for upload, ingest, and Q&A endpoints
- **Groq LLM** — powered by `llama-3.3-70b-versatile` via Groq for fast inference

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
ingest.py ──── PyPDFLoader ──── Chapter Detection (regex)
    │
    ▼
RecursiveCharacterTextSplitter (500 tokens, 50 overlap)
    │
    ▼
FastEmbed (BAAI/bge-small-en-v1.5) ──── ChromaDB (per-document vectorstore)
    │
    ▼
rag.py ──── smart_answer()
    │           │
    │           ├── 1. LLM generates 2-3 search queries from the question
    │           ├── 2. Semantic search across all queries (k=6 each)
    │           └── 3. LLM answers using retrieved context + chat history
    │
    ▼
chatapp.py ──── Streamlit UI ──── chat_store.py (JSON-based chat persistence)
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/Ashlesha95/rag-chatbot.git
cd rag-chatbot
```

### 2. Set up environment

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### 3. Add your Groq API key

```bash
cp .env.example .env
```

Edit `.env` and add your key:
```
GROQ_API_KEY=your-groq-api-key-here
```

Get a free API key at [console.groq.com](https://console.groq.com)

### 4. Run the app

```bash
streamlit run chatapp.py
```

Open [http://localhost:8501](http://localhost:8501)

---

## 📖 How to Use

1. **Upload a PDF** using the sidebar expander
2. **Click Process** — the app ingests, chunks, detects chapters, and indexes the document
3. **Click New Chat** under your document to start a session
4. **Ask questions** — chapter summaries, specific events, character questions, anything
5. **Switch between chats** or delete them from the sidebar

---

## 📁 Project Structure

```
rag-chatbot/
├── chatapp.py          ← Streamlit UI + session management
├── rag.py              ← RAG chain, smart_answer(), chapter Q&A
├── ingest.py           ← PDF loading, chapter detection, ChromaDB indexing
├── chat_store.py       ← Chat session persistence (JSON)
├── main.py             ← FastAPI REST API (alternative to Streamlit)
├── requirements.txt    ← Python dependencies
├── .env.example        ← Environment variable template
├── .gitignore
│
├── docs/               ← Uploaded PDFs (git-ignored)
├── vectorstores/       ← ChromaDB indexes per document (git-ignored)
└── chat_history/       ← Saved chat sessions (git-ignored)
```

---

## 🔌 REST API (FastAPI)

An alternative FastAPI backend is available via `main.py`:

```bash
uvicorn main:app --reload
```

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Health check |
| `/upload` | POST | Upload a PDF file |
| `/ingest` | POST | Index uploaded PDFs |
| `/ask` | POST | Ask a question (`{"text": "your question"}`) |

---

## ⚙️ Configuration

| Parameter | Default | Location | Description |
|---|---|---|---|
| Chunk size | 500 | `ingest.py` | Token size per chunk |
| Chunk overlap | 50 | `ingest.py` | Overlap between chunks |
| Retrieval k | 10 | `rag.py` | Chunks retrieved per query |
| Search queries | 3 | `rag.py` | LLM-generated queries per question |
| History window | 8 | `rag.py` | Recent messages used as context |
| LLM model | `llama-3.3-70b-versatile` | `rag.py` | Groq model |
| Embedding model | `BAAI/bge-small-en-v1.5` | `ingest.py` / `rag.py` | FastEmbed model |

---

## 🛣️ Roadmap

- [ ] Support for DOCX and TXT files
- [ ] Web page ingestion via URL
- [ ] Docker setup
- [ ] Export chat history as PDF
- [ ] Multi-document cross-search

---

## 🧰 Tech Stack

| Layer | Tool |
|---|---|
| UI | [Streamlit](https://streamlit.io) |
| REST API | [FastAPI](https://fastapi.tiangolo.com) |
| LLM | [Groq](https://groq.com) — llama-3.3-70b-versatile |
| Embeddings | [FastEmbed](https://github.com/qdrant/fastembed) — BAAI/bge-small-en-v1.5 |
| Vector DB | [ChromaDB](https://www.trychroma.com) |
| RAG Framework | [LangChain](https://langchain.com) |
| PDF Parsing | [PyPDF](https://pypdf.readthedocs.io) |

---

## 📄 License

MIT — use it, modify it, build on it.
