# EOffice RAG API

Vietnamese-focused Retrieval-Augmented Generation (RAG) API built on **FastAPI + FAISS + SQLite**, designed for eOffice document corpora.

---

## Architecture Overview

```
POST /orchestrate  ──────────────────────────────────────────────────────────┐
       │                                                                      │
       ▼                                                                      │
[Phase 0] IntentClassifier  (LLM + heuristic fallback)                       │
       │                                                                      │
       ├── intent = "question" ──────────────────────────────────────────────┤
       │                                                                      │
       │   POST /query  (also callable directly, backward-compatible)        │
       │          │                                                           │
       │          ▼                                                           │
       │   [Phase 1] Redis Semantic Cache                                     │
       │          │ miss                                                      │
       │          ▼                                                           │
       │   [Phase 2] Gemini Flash Router                                      │
       │   (HyDE expansion + intent → category)                              │
       │          │                                                           │
       │          ▼                                                           │
       │   [Phase 3] FAISS + SQLite Retrieval                                 │
       │   (child search → parent JOIN → context)                            │
       │          │                                                           │
       │          ▼                                                           │
       │   [Phase 4] LLM Generator                                            │
       │   (Gemini / Ollama / OpenAI-compat)                                 │
       │          │                                                           │
       │          ▼                                                           │
       │   Answer + [Nguồn N] citations  ◄──────────────────────────────────┤
       │                                                                      │
       └── intent = "task_assignment" ────────────────────────────────────── ┤
                  │                                                           │
                  ▼                                                           │
          TaskService                                                         │
          • Extract: assignee(s), title, deadline, priority                  │
          • Persist → SQLite  tasks  table                                   │
          • Return TaskResult (task_id, status=pending, ...)  ◄──────────────┘


POST /ingest/*                           DocumentProcessor
       │                                 (PDF·DOCX·TXT·MD·OCR)
       ▼                                         │
Chunker                                          ▼
(Parent 1000tok → Child 256tok)         Vietnamese Embedding
       │                                (dangvantuan/vietnamese-embedding)
       ▼                                         │
  SQLite  +  FAISS IndexIDMap2   ◄───────────────┘
```

---

## Directory Structure

```
rag_eoffice/
├── app/
│   ├── main.py                      # FastAPI app + lifespan
│   ├── routes/
│   │   ├── orchestrate.py           # POST /orchestrate  ← NEW
│   │   ├── ingest.py                # POST /ingest/*
│   │   ├── query.py                 # POST /query  (still available)
│   │   └── health.py                # GET /health/*
│   └── services/
│       ├── orchestrator_service.py  # Intent-based router  ← NEW
│       ├── task_service.py          # Task persistence layer  ← NEW
│       ├── ingest_service.py        # Ingestion pipeline orchestrator
│       └── query_service.py         # 4-phase RAG query pipeline
├── core/
│   ├── config.py                    # Pydantic-settings (reads .env)
│   ├── database.py                  # SQLAlchemy ORM models + async sessions
│   └── logging_config.py            # Loguru structured logging
├── engine/
│   ├── intent_classifier.py         # LLM intent detection  ← NEW
│   ├── document_processor.py        # Text extraction (PDF/DOCX/OCR)
│   ├── chunker.py                   # Parent→child chunking
│   ├── embedder.py                  # Vietnamese embedding model
│   ├── faiss_store.py               # FAISS index CRUD
│   ├── llm_client.py                # Unified Gemini/Ollama/OpenAI client
│   ├── cache.py                     # Redis semantic cache
│   └── prompt_templates.py          # System + user prompt templates
├── data/                            # Static reference documents
├── media/                           # Uploaded / ingested files live here
├── db/                              # SQLite database file
├── faiss_store/                     # FAISS index + ID map
├── logs/                            # Rotating log files
├── .env.example                     # Environment variable template
└── requirements.txt
```

---

## Quick Start

### 1. Prerequisites

```bash
# Python 3.10+
python --version
```

### 2. Install LibreOffice (`soffice`)

The ingestion pipeline uses `soffice` for Office document conversion. Install **before** starting the API.

| Platform | Command |
| :--- | :--- |
| **Windows** (WinGet) | `winget install -e --id TheDocumentFoundation.LibreOffice` |
| **Windows** (Chocolatey) | `choco install libreoffice-fresh -y` |
| **Ubuntu / Debian** | `sudo apt-get update && sudo apt-get install -y libreoffice` |
| **Fedora / RHEL / CentOS** | `sudo dnf install -y libreoffice` |
| **macOS** (Homebrew) | `brew install --cask libreoffice` |

Verify: `soffice --version`

### 3. Install Python dependencies

```bash
git clone <repo>
cd api-tan-cang

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 4. Configure

```bash
cp .env.example .env
```

Minimum required fields:

```dotenv
# LLM provider (used by both RAG generator and intent classifier)
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here

# Or use Ollama (local, zero cost)
# LLM_PROVIDER=ollama
# OLLAMA_BASE_URL=http://localhost:11434
# OLLAMA_MODEL=llama4:scout
```

### 5. Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

---

## Usage Guide

### Step 1 — Ingest documents

**Option A: Ingest a directory**
```bash
unrar x EOFFICE_sample.rar ./media/
curl -X POST http://localhost:8000/ingest/directory \
  -H "Content-Type: application/json" \
  -d '{"directory": "./media", "recursive": true}'
```

**Option B: Upload a single file**
```bash
curl -X POST http://localhost:8000/ingest/upload \
  -F "file=@document.pdf" \
  -F "category=announcement"
```

**Option C: Ingest by path**
```bash
curl -X POST http://localhost:8000/ingest/file \
  -H "Content-Type: application/json" \
  -d '{"file_path": "./media/EOFFICE/VanBan/circular.pdf"}'
```

---

### Step 2 — Orchestrate (unified endpoint — recommended)

`POST /orchestrate` is the single entry-point for all queries. The system
**automatically detects** whether the input is a question or a task assignment
and routes accordingly.

#### Example A — Question (routes to RAG pipeline)

```bash
curl -X POST http://localhost:8000/orchestrate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Thủ tục đăng ký dự tuyển đào tạo thạc sĩ nước ngoài năm 2026 như thế nào?",
    "category_hint": "announcement"
  }'
```

**Response:**
```json
{
  "intent": "question",
  "confidence": 0.97,
  "reasoning": "Câu hỏi tra cứu thông tin về thủ tục đăng ký.",
  "rag_result": {
    "question": "Thủ tục đăng ký dự tuyển...",
    "answer": "Theo thông báo số 5970... [Nguồn 1].",
    "sources": [ { "source_index": 1, "original_name": "TB 5970...", "score": 0.923 } ],
    "from_cache": false,
    "elapsed_seconds": 2.847
  },
  "task_result": null,
  "elapsed_seconds": 3.01
}
```

#### Example B — Task assignment (routes to TaskService)

```bash
curl -X POST http://localhost:8000/orchestrate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Giao cho anh Minh và chị Lan soạn thảo báo cáo quý II trước ngày 30/6, ưu tiên cao."
  }'
```

**Response:**
```json
{
  "intent": "task_assignment",
  "confidence": 0.96,
  "reasoning": "Phát hiện từ khóa giao việc: 'Giao cho', có chỉ định người nhận và deadline.",
  "rag_result": null,
  "task_result": {
    "task_id": "e3a7c2f1-...",
    "title": "Soạn thảo báo cáo quý II",
    "description": "Giao cho anh Minh và chị Lan soạn thảo báo cáo quý II trước ngày 30/6, ưu tiên cao.",
    "assignees": ["Minh", "Lan"],
    "deadline": "2025-06-30",
    "priority": "high",
    "category": null,
    "status": "pending",
    "created_at": "2025-04-06T08:00:00+00:00"
  },
  "elapsed_seconds": 0.74
}
```

---

### Step 3 — Query directly (backward-compatible)

The original `/query` endpoint is still available and unchanged:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Quy định nghỉ phép năm 2025?",
    "category_hint": "policy"
  }'
```

---

### Step 4 — Manage tasks

```bash
# List all pending tasks
curl "http://localhost:8000/orchestrate/tasks?status=pending"

# Filter by assignee
curl "http://localhost:8000/orchestrate/tasks?assignee=Minh"

# Get a specific task
curl "http://localhost:8000/orchestrate/tasks/e3a7c2f1-..."
```

---

### Step 5 — Check stats

```bash
curl http://localhost:8000/health/stats
```

---

## Intent Detection

The orchestrator uses a two-layer detection strategy:

| Layer | Mechanism | Trigger |
|---|---|---|
| Primary | LLM (same provider as RAG) | Always attempted first |
| Fallback | Vietnamese regex heuristics | LLM timeout or error |

**Task-assignment signals detected:**
- `giao cho`, `giao việc` — direct delegation
- `yêu cầu … thực hiện` — formal instruction
- `nhờ … hoàn thiện` — polite assignment
- `phân công`, `chỉ đạo` — managerial directives
- `assign`, `triển khai ngay` — mixed Vietnamese/English

**Extracted task metadata:**
| Field | Description |
|---|---|
| `title` | Short task title (LLM-generated) |
| `description` | Full task description |
| `assignees` | List of names / emails mentioned |
| `deadline` | ISO-8601 date or descriptive string |
| `priority` | `low` / `normal` / `high` / `urgent` |
| `category` | RAG category if contextually relevant |
| `status` | Always `pending` on creation |

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` / `ollama` / `openai` |
| `GEMINI_API_KEY` | — | Required when provider=gemini |
| `EMBEDDING_MODEL` | `dangvantuan/vietnamese-embedding` | HuggingFace model ID |
| `EMBEDDING_DEVICE` | `cpu` | `cpu` / `cuda` / `mps` |
| `PARENT_CHUNK_SIZE` | `1000` | Tokens per parent chunk |
| `CHILD_CHUNK_SIZE` | `256` | Tokens per child chunk (embedded) |
| `FAISS_TOP_K` | `10` | Child chunks retrieved per query |
| `PARENT_CONTEXT_TOP_N` | `4` | Parent chunks sent to LLM |
| `ENABLE_HYDE` | `true` | Enable HyDE for long queries |
| `QUERY_MAX_TOKENS` | `400` | Token threshold to trigger HyDE |
| `REDIS_ENABLED` | `false` | Enable semantic cache |
| `CACHE_SIMILARITY_THRESHOLD` | `0.90` | Cosine similarity for cache hit |

---

## LLM Provider Guide

### Gemini (Cloud, recommended)
```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=AIza...
GEMINI_ROUTER_MODEL=gemini-1.5-flash
GEMINI_GENERATOR_MODEL=gemini-1.5-flash
```
Cost: ~$0.075/1M tokens (flash). ~1 000 queries/day ≈ $0.05/month.

### Ollama (Local, zero cost)
```bash
ollama pull llama3.2
ollama serve
```
```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
```
Requires: 8 GB+ RAM. GPU recommended for <5 s latency.

### OpenAI-compatible
```dotenv
LLM_PROVIDER=openai
OLLAMA_MODEL=gpt-4o-mini
```

---

## Performance Expectations

| Phase | Latency | Notes |
|---|---|---|
| Intent classification | 400–700 ms | Gemini Flash; <1 ms on heuristic fallback |
| Task persistence | <10 ms | SQLite async write |
| Embedding (CPU) | 20–50 ms | 768-dim, 256 tokens |
| FAISS search | <5 ms | In-memory, 100k vectors |
| Gemini Flash routing | 500–800 ms | Skipped with `category_hint` |
| LLM generation | 1–3 s | Gemini Flash cloud |
| **Total /orchestrate (question)** | **2–5 s** | Cache hit: <50 ms |
| **Total /orchestrate (task)** | **<1 s** | No RAG phases needed |

---

## Development

```bash
# Run tests
pytest tests/ -v

# Format
black . && isort .

# Type check
mypy app/ core/ engine/ --ignore-missing-imports
```

---

## Troubleshooting

**`EMBEDDING_MODEL not found`**
The model downloads automatically on first run (~500 MB). Ensure internet access.

**`FAISS index is empty`**
Run ingest before querying: `POST /ingest/directory {"directory": "./media"}`

**`Gemini API error`**
Check `GEMINI_API_KEY` in `.env`. For local-only use, switch to `LLM_PROVIDER=ollama`.

**Intent always classified as `question`**
The LLM may be failing silently and falling back to the heuristic. Check logs for
`"LLM intent classification failed"` and verify `GEMINI_API_KEY` is valid.

---

## Credits

- Embedding: [dangvantuan/vietnamese-embedding](https://huggingface.co/dangvantuan/vietnamese-embedding)
- Vector store: [FAISS](https://github.com/facebookresearch/faiss)
- Framework: [FastAPI](https://fastapi.tiangolo.com/)
- Architecture: designed for [EOffice](https://eoffice.vn/) Vietnamese document corpora