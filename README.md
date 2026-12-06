# CaseLens AI

[![CI](https://github.com/kazihalim00/caselens-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/kazihalim00/caselens-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-RAG-009688)

**A legal document assistant that answers only from your documents, cites the page, and says "not found" instead of guessing.**

Lawyers and paralegals spend hours searching long PDFs for one clause, deadline or party. CaseLens AI lets them upload case files, ask questions in plain language, and get answers grounded in the exact page, plus structured task extraction and a contract risk review.

## Features

| | What it does | How |
|---|---|---|
| **Cited Q&A (RAG)** | Ask a question about a case; get an answer with `[Page N]` citations and the source files | PDF → chunks → ChromaDB vector search (filtered by case) → LLM with a strict grounding prompt |
| **Abstention** | If the answer is not in the documents, it says so and shows no sources | Fixed "not found" contract in the system prompt, detected server-side (`answered: false`) |
| **Case isolation** | Documents of one case never leak into answers for another | Every chunk stores `case_number`; retrieval uses a metadata filter |
| **Task extraction** | Parties, deadlines, action items and a summary as JSON | LLM JSON mode + Pydantic validation that tolerates imperfect model output |
| **Risk review** | Risk level, red-flag clauses with reasons, missing clauses, recommendation | Same structured-output pipeline with a risk-analyst prompt |
| **Workspace UI** | 3-column web app: upload & cases, chat, analysis panels | Single static page served by FastAPI |

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
        A[PDF upload] --> B[PyMuPDF<br/>text per page]
        B --> C[Chunk 500 chars<br/>100 overlap]
        C --> D[(ChromaDB<br/>embeddings + metadata<br/>case, file, page)]
    end
    subgraph Answering
        Q[Question + case #] --> R[Vector search<br/>top-k, where case = #]
        D --> R
        R --> P[Prompt: excerpts tagged<br/>with page numbers]
        P --> L[LLM via Groq<br/>temperature 0]
        L --> S{Answer in<br/>excerpts?}
        S -- yes --> Y[Answer + cited sources]
        S -- no --> N[“Not found”, no sources]
    end
```

```
app/
  main.py          FastAPI app factory and routes
  config.py        settings from environment / .env
  pdf.py           PDF reading, whitespace cleanup, chunking
  vector_store.py  ChromaDB wrapper (index, search, list, replace on re-upload)
  llm.py           LLM interface + Groq implementation (swappable, mockable)
  prompts.py       all prompts in one reviewed place
  schemas.py       request/response models and LLM-output validation
static/index.html  web UI
tests/             31 tests; run offline with a fake LLM and a local embedding
```

## Quick start

```bash
git clone https://github.com/kazihalim00/caselens-ai.git
cd caselens-ai
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your GROQ_API_KEY (free at console.groq.com)
uvicorn app.main:app --reload --port 8001
```

Open http://127.0.0.1:8001 for the app, or http://127.0.0.1:8001/docs for the interactive API docs.

The first upload downloads ChromaDB's default embedding model (all-MiniLM-L6-v2, about 80 MB) once.

**With Docker**

```bash
docker build -t caselens-ai .
docker run -p 8000:8000 --env-file .env -v caselens-data:/data caselens-ai
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/upload-document?case_number=101` | Index a PDF for a case (re-uploading the same file replaces it) |
| `GET` | `/documents?case_number=101` | List indexed files (all cases if omitted) |
| `POST` | `/ask` | `{"case_number": 101, "question": "...", "client_name": "..."}` → answer, `answered`, `sources` |
| `POST` | `/extract-tasks` | PDF → parties, deadlines, action items, summary |
| `POST` | `/analyze-risks` | PDF → risk level, red flags, missing clauses, recommendation |
| `GET` | `/health` | Status, whether the LLM key is configured, chunk count |

Example answer:

```json
{
  "client": "John Doe",
  "case_number": 101,
  "answer": "The tenant must give 60 days written notice [Page 2].",
  "answered": true,
  "sources": [{ "filename": "lease.pdf", "page": 2 }]
}
```

Errors use proper HTTP status codes with a readable `detail`: 404 unknown case, 413 file too large, 415 not a PDF, 422 no extractable text (scanned PDF), 502 bad LLM output, 503 missing API key.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q        # 31 tests, no network or API key needed
ruff check .
```

The LLM is behind a small interface (`app/llm.py`), so tests inject a fake model and an offline bag-of-words embedding. They cover chunking, upload validation, re-upload replacement, case isolation, citation and abstention behaviour, imperfect JSON from the model, truncation of long documents and error codes. CI runs lint and tests on every push.

## Design decisions

- **Cite or abstain.** For legal work a wrong answer is worse than no answer, so the prompt forbids outside knowledge and the API reports `answered: false` with no sources when the model abstains.
- **Sources follow citations.** The `sources` list contains the retrieved pages the answer actually cites, not every retrieved chunk.
- **Page-aware chunks.** Chunking happens per page, so every chunk knows its page number and citations stay exact.
- **Validate model output.** JSON from the LLM goes through Pydantic models that coerce common mistakes (a string instead of a list, lowercase risk level) instead of crashing the request.
- **Honest limits.** Extraction and risk review read the first `MAX_ANALYSIS_CHARS` characters; the response says `truncated: true` when a document was longer.

## Limitations and roadmap

- [ ] OCR for scanned PDFs (currently rejected with a clear message)
- [ ] Map-reduce extraction so long contracts are analysed in full
- [ ] Retrieval evaluation set (hit rate, citation accuracy, abstention rate)
- [ ] Hybrid search (BM25 + vectors) for exact clause numbers and names
- [ ] Authentication and per-user case access

## Tech stack

Python · FastAPI · Pydantic · PyMuPDF · ChromaDB · Groq (`openai/gpt-oss-120b`) · Tailwind CSS · pytest · GitHub Actions · Docker
