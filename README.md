# 📚 DocuMind AI: Ultra-Fast Zero-Hallucination RAG Document Chatbot

A high-performance, production-ready Retrieval-Augmented Generation (RAG) Document Chatbot Web Application designed to handle large PDF and text documents (500–1000+ pages) with typically 5–7 second response times (measured on the live demo) and grounded answers strictly from document content, with a mandatory absence rule when the answer is not in the document.

---

## 🏛️ System Architecture

Built in accordance with [`archtecture.md`](./archtecture.md):

```
┌─────────────────────────────────────────────────────────────┐
│                 React.js Frontend (Vite)                    │
│   • Drag-and-Drop Ingestion with Real-Time SSE Progress Bar │
│   • Streaming Chat Interface (Token-by-Token Rendering)     │
│   • Source Citation Inspector Drawer (Top 3 Chunks)         │
└──────────────────────────────┬──────────────────────────────┘
                               │ HTTP / SSE
┌──────────────────────────────▼──────────────────────────────┐
│                Node.js API Gateway (Express)                │
│   • JWT session token (falls back to guest until JWT_SECRET is set)│
│   • Secure Disk Buffer & In-Memory Audit Log                │
│   • Real-Time SSE Stream Relay                              │
└──────────────────────────────┬──────────────────────────────┘
                               │ High-Speed Asynchronous REST
┌──────────────────────────────▼──────────────────────────────┐
│                FastAPI Core AI Backend Engine               │
│   • PyMuPDF (fitz): Sub-second C-level text extraction      │
│   • RecursiveCharacterTextSplitter: 1000 char, 200 overlap  │
│   • Local Embeddings: all-MiniLM-L6-v2 via ChromaDB default (ONNX, 0% API cost)│
│   • ChromaDB HNSW Index: Persistent + MD5 Hash Cache (0s)   │
│   • Hybrid Retrieval: Dense Cosine (Top 10) + BM25 (Top 10) │
│   • Reranker: Hybrid Relevance Reranking (lexical, no Cross-Encoder)│
│   • LLM Generation: Groq openai/gpt-oss-120b Streaming API (config default; override with GROQ_MODEL)│
│   • Document Summary: map-reduce TL;DR + key points per document (see below)│
│   • Strict Guardrails: Mandatory Absence Urdu/Roman Rule    │
└─────────────────────────────────────────────────────────────┘
```

---

## ⚡ Quick Start

### 1. Add your Groq API Key
Open `.env` in the root directory:
```env
GROQ_API_KEY=your_actual_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```
> *Note: You can obtain a free Groq API key at [console.groq.com](https://console.groq.com).*

### 2. Launch Everything in One Click (Windows)
Double-click `start_all.bat` or run in terminal:
```cmd
start_all.bat
```

This launches all 3 tiers automatically:
- **React Frontend**: http://localhost:5173
- **Node.js Gateway**: http://localhost:3000
- **FastAPI Core AI**: http://127.0.0.1:8000/docs

---

## 🛠️ Individual Manual Launch

### Backend (Python FastAPI)
```powershell
cd backend
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Gateway (Node.js)
```powershell
cd gateway
node server.js
```

### Frontend (React + Vite)
```powershell
cd frontend
npm.cmd run dev
```

---

## 🧪 Verification & Benchmarks

### 1. Run Pipeline Verification Test
```powershell
cd backend
.venv\Scripts\python.exe tests\verify_pipeline.py
```

### 2. Evaluation
There is no RAGAS (or other) evaluation harness in this repo yet, so no Faithfulness / Answer Relevance / Context Precision numbers have been measured and none are claimed. `backend/tests/` has pytest unit/API tests for the summarizer and endpoints; run them with:

```powershell
cd backend
.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## 🛡️ Strict Guardrail Laws Enforced
If an answer is not directly stated in the uploaded document context, the LLM will reply with:
> `"Mujhe is ka jawab uploaded document me nahi mila."`

---

## 📝 Document Summary (Phase 1)

One click per document produces a short, concise, grounded summary — map-reduce over the document's stored ChromaDB chunks, cached as JSON so repeat requests cost no LLM call.

- **Short:** TL;DR (3–5 lines) + 5 key points
- **Detailed:** short + important numbers/dates + action items
- **Endpoints:** `POST /api/documents/{doc_id}/summary` (`{"detail": "short"|"detailed", "force": false}`) and `GET /api/documents/{doc_id}/summary?detail=short`
- **UI:** "Summarize" button on each document card and in the chat header opens the summary side panel (copy + regenerate included). Summaries are deleted with their document.
