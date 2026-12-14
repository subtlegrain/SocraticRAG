# SocraticRAG

A multilingual, multimodal RAG tutor. Upload a research paper (English or Nepali). The app reads its text, figures, tables and equations, writes questions from recall to critique, and then tutors you through each one Socratically: hints first, never the answer up front, with the paper's own figures and generated diagrams.

[![CI](https://github.com/subtlegrain/SocraticRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/subtlegrain/SocraticRAG/actions/workflows/ci.yml)

## What it does

| Capability | How |
|---|---|
| PDF ingestion | PyMuPDF text with font cues, structure-aware chunking (section-bounded, sentence overlap, header/footer removal, contextual chunk headers) |
| Figures, tables, equations | Geometric detection, PNG crops, vision-model descriptions, tables as rows and Markdown, equations as text and LaTeX |
| Retrieval | Qdrant named dense + sparse vectors; BM25 weights with server-side IDF; hybrid search fused with Reciprocal Rank Fusion |
| Grounded Q&A | Sources fenced as data (prompt-injection hardening), citation numbers validated against what was retrieved, page and figure links |
| Question generation | Concept map with prerequisite ordering, one grounded question per level (recall, understanding, application, critique) |
| Socratic tutor | LangGraph state machine: diagnose, evaluate, hint ladder, challenge misconceptions, explain, mastery check; SQLite-checkpointed sessions |
| Answer-leak guard | n-gram check plus an LLM judge for paraphrased or translated answers; student text fenced against injection |
| Visual teaching | Paper figures, Plotly charts from numeric tables (no invented numbers), KaTeX step-by-step equations, validated Mermaid diagrams |
| Multilingual | Script-aware language detection; garbled Devanagari pages re-read from page images by the vision model; replies in the student's language |
| Providers | Gemini (LLM, vision, embeddings) with retries; Groq fallback; FastEmbed local embeddings; deterministic fakes for offline runs |
| Operations | JSON logs with request ids, Prometheus metrics, OpenTelemetry traces, API-key auth, rate limiting, readiness probe, Alembic migrations, Docker |

## Architecture

```mermaid
flowchart LR
  subgraph Client
    UI[Streamlit UI] -->|HTTP + X-API-Key| API
  end
  subgraph Service[FastAPI service]
    API[Routes + Guard<br/>auth, rate limit, request id] --> ING[Ingestion<br/>parse, media, repair, chunk]
    API --> RET[Retriever<br/>hybrid RRF]
    API --> QG[Question generator]
    API --> TUT[Tutor graph<br/>LangGraph]
    ING --> EMB[Embedder]
    RET --> EMB
    QG --> LLM
    TUT --> LLM[LLM client<br/>Gemini / Groq fallback]
    ING --> LLM
  end
  ING --> SQL[(SQLite<br/>papers, chunks, questions)]
  ING --> QD[(Qdrant<br/>dense + sparse)]
  RET --> QD
  RET --> SQL
  TUT --> CK[(Checkpoints<br/>SQLite)]
  API -.metrics.-> PROM[Prometheus]
  API -.OTLP traces.-> OTEL[Jaeger / Tempo / Langfuse]
```

Ingestion runs as a background task: the paper moves `pending -> processing -> ready` (or `failed` with a reason), then questions are generated with their own status. Interrupted ingestions are marked failed at startup so the same file can be uploaded again.

### Tutor state machine

```mermaid
stateDiagram-v2
  [*] --> diagnose: start session
  diagnose --> evaluate: student answers
  evaluate --> mastery_check: correct
  evaluate --> hint: partial / stuck on first try
  evaluate --> challenge: misconception
  evaluate --> explain: stuck after a hint / ladder exhausted
  hint --> evaluate: student answers
  challenge --> evaluate: student answers
  explain --> mastery_check
  mastery_check --> complete: correct / attempts used
  mastery_check --> hint: not yet
  complete --> [*]
```

One graph run per student turn; state (hint level, misconceptions, mastered concepts, transcript) is checkpointed per session, so sessions survive restarts.

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra ui            # add --extra local for FastEmbed embeddings
cp .env.example .env          # set GEMINI_API_KEY for real answers
uv run uvicorn socraticrag.api:app --reload
uv run --extra ui streamlit run ui/app.py
```

No API key? Run fully offline with deterministic stand-ins (useful for demos and development):

```bash
LLM_PROVIDER=fake EMBEDDING_PROVIDER=hash uv run uvicorn socraticrag.api:app
```

With Docker (API, Qdrant server, UI; add `--profile observability` for Jaeger):

```bash
docker compose up --build     # API :8000, UI :8501, Qdrant :6333
```

OpenAPI docs are served at `/docs`.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/papers` | Upload a PDF (202; ingestion and question generation run in the background) |
| POST | `/papers/import` | Import by arXiv id/URL (title, authors, abstract from arXiv) or any direct https PDF link (SSRF-guarded) |
| GET | `/papers`, `/papers/{id}` | List papers; poll status, language, page count |
| DELETE | `/papers/{id}` | Remove paper, chunks, vectors and files |
| POST | `/papers/{id}/ask` | Grounded answer with page, figure and equation citations |
| GET | `/papers/{id}/search?q=&kinds=` | Raw hybrid retrieval (debug and evals) |
| GET | `/papers/{id}/chunks/{chunk_id}/image` | Figure, table or equation crop |
| GET | `/papers/{id}/pages/{n}/image?highlight=` | Original page as PNG, with a cited chunk highlighted |
| GET | `/papers/{id}/concepts` | Concept map, prerequisites first |
| GET | `/papers/{id}/questions?level=` | Questions, easiest level first (reference answers withheld) |
| POST | `/papers/{id}/questions:regenerate` | Re-run question generation |
| POST | `/tutor/sessions` | Start a tutoring session on a question |
| POST | `/tutor/sessions/{id}/messages` | Send the student's reply |
| GET | `/tutor/sessions/{id}` | Transcript, phase, hints used, misconceptions, mastery |
| GET | `/usage` | Model calls used and left today, pauses, cache hits |
| GET | `/health`, `/ready`, `/metrics` | Liveness, dependency readiness, Prometheus |

## Configuration

All settings come from environment variables or `.env` (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | empty | Gemini key (checked on first use, not at startup) |
| `GROQ_API_KEY` | empty | Enables Groq as failover for text calls |
| `LLM_PROVIDER` | `gemini` | `gemini` or `fake` |
| `EMBEDDING_PROVIDER` | `gemini` | `gemini`, `fastembed` or `hash` |
| `GEMINI_MODEL`, `GEMINI_THINKING_LEVEL` | `gemini-3.5-flash`, `low` | Live tutoring and answers |
| `GEMINI_FAST_MODEL` | `gemini-3.5-flash-lite` | Background work: figure descriptions, questions, leak checks |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embeddings |
| `MAX_MEDIA_DESCRIPTIONS`, `MAX_EQUATIONS` | `15`, `25` | Vision calls and equation items per paper |
| `LLM_DAILY_LIMIT_PER_MODEL` | `0` (unlimited) | Our own daily cap per model; set `20` on the Gemini free tier |
| `LLM_CACHE_ENABLED`, `LLM_CACHE_TTL_HOURS` | `true`, `168` | Reuse answers to identical model requests |
| `QDRANT_URL` | empty | Qdrant server; empty uses embedded mode under `DATA_DIR` |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` or `dense` |
| `EXTRACT_MEDIA`, `OCR_FALLBACK` | `true` | Figure/table/equation chunks; page-image repair of garbled text |
| `API_KEYS` | empty | Comma-separated keys for `X-API-Key`; empty disables auth (dev only) |
| `RATE_LIMIT_PER_MINUTE` | `120` | Per-client token bucket; `0` disables |
| `LOG_JSON`, `OTEL_ENDPOINT` | `false`, empty | JSON logs; OTLP/HTTP trace export |

## Evaluation

Every retrieval change was measured before and after and kept only if it helped (or, where results were mixed, the trade-off is stated). The fixtures are written for this project: a 4-page English explainer on attention and a 3-page Nepali one.

```bash
uv run python -m evals.run_retrieval_eval --embedder fastembed --k 1
uv run python -m evals.run_tutor_eval            # needs GEMINI_API_KEY; --offline checks the harness
```

**Retrieval** (25 questions; hit@1, which separates the variants on papers this short):

| Step | Embedder | English | Nepali |
|---|---|---|---|
| Dense only | bge-small-en-v1.5 | 0.933 | 0.500 |
| + BM25 hybrid (RRF) | bge-small-en-v1.5 | 0.933 | **0.800** |
| Dense only | multilingual-MiniLM-L12-v2 | 0.867 | 0.500 |
| + BM25 hybrid (RRF) | multilingual-MiniLM-L12-v2 | 0.933 | 0.800 |
| Dense only | gemini-embedding-001 | 1.000 | 0.900 |
| + BM25 hybrid (RRF) | gemini-embedding-001 | **1.000** | **1.000** |

History on the English set: hybrid search raised hit@1 from 0.917 to 1.000 (12 text questions). Adding figure, table and equation chunks raised the lexical baseline from 0.800 to 0.933 but cost one question with bge-small (1.000 to 0.933); they stay on because the tutor teaches with them. BM25 is what makes Nepali work for neural embedders.

With Gemini embeddings (the default), hybrid retrieval ranks the right page first for every question in both languages; Gemini's multilingual embeddings are what lift dense-only Nepali from 0.5 to 0.9. Retrieval evals use placeholder media descriptions (fake LLM), so vision quality is not part of these numbers. `gemini-embedding-2` is not supported yet: it returns one vector per request rather than per text, which the client detects and rejects.

## Engineering notes

- **Provider-neutral core.** Everything depends on two small protocols (`LLMClient`, `Embedder`); providers, fallbacks and instrumentation are decorators chosen from settings. Tests and CI run on deterministic fakes; real-provider tests stub the transport.
- **One collection per embedder.** Switching embedding models never mixes incompatible vectors.
- **Errors in one place.** All exceptions and handlers live in `deps.py`; responses are `{"error", "detail"}` with stable status codes, and internals never reach the client.
- **Usage safeguards.** Every model call passes a response cache, a per-model daily budget kept in SQLite (reserved atomically before the call), and a circuit breaker that stops calling a model once the provider reports its quota exhausted. When a budget is gone the call fails fast or falls back to Groq; `/usage` and the UI show what is left.
- **Degrade, don't fail.** A vision outage falls back to captions; garbled pages keep their extracted text if transcription fails; question generation failure leaves Q&A working.
- **Concurrency.** Embedded Qdrant is serialised with a lock; tutor sessions take a per-session lock; SQLite runs in WAL mode.
- **Security.** Constant-time API-key checks, bounded rate-limit memory, bounded metric labels, path-confined asset serving, fenced untrusted text, Mermaid allow-list, non-root container, gitleaks in pre-commit, `pip-audit` in CI.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy                      # strict
uv run pytest -q --cov           # 83 tests, ~6 s, coverage gate 85%
uv run pytest -m smoke           # end-to-end flows
uvx pre-commit install
```

CI runs lint, strict typing, tests with coverage, a dependency audit, and a Docker job that builds the image, starts it, and checks health, readiness and an upload.

```
src/socraticrag/
  api.py            routes and app factory        deps.py       settings, errors, handlers
  container.py      service wiring                db.py         SQLAlchemy models, migrations
  security.py       auth, rate limiting           observability.py  logs, metrics, traces
  ingest/           pdf, chunking, media, language, pipeline
  retrieval/        sparse (BM25), store (Qdrant), retriever, answer
  llm/              protocols, Gemini, Groq + fallback, FastEmbed, fakes
  tutor/            questions, graph (LangGraph), visuals, service
  migrations/       Alembic
ui/app.py           Streamlit client
evals/              retrieval and tutor evals
tests/              unit/, e2e/ (smoke), fixtures/ (generated PDFs)
```

## Limitations

- The rate limiter is per process; with several replicas use a shared store or the gateway's limiter.
- PyMuPDF is the only parser; Docling/MinerU and BGE-M3 were not compared (PyTorch-scale dependencies).
- Fixture papers are short, so retrieval scores saturate; a larger labelled set is the next step for evaluation.
