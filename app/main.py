"""CaseLens AI HTTP API.

Run locally:  uvicorn app.main:app --reload --port 8001
Docs:         http://127.0.0.1:8001/docs
"""

import logging
from pathlib import Path

import chromadb
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, security
from .config import Settings
from .config import settings as default_settings
from .grounding import (
    Evidence,
    appears_in,
    extractive_select,
    guard,
    parse_selected_ids,
    sentences_in_span,
    verify_quote,
    with_context,
)
from .llm import LLM, GroqLLM, LLMError, parse_json
from .pdf import PDFError, chunk_spans, normalize_whitespace, read_pdf_pages
from .prompts import (
    BRIEF_SYSTEM,
    EXTRACT_SYSTEM,
    NOT_FOUND_ANSWER,
    QA_SYSTEM,
    RISK_SYSTEM,
    TIMELINE_SYSTEM,
    build_document_text,
    build_qa_prompt,
)
from .schemas import (
    AskRequest,
    AskResponse,
    BriefResponse,
    ClientBrief,
    DeleteResponse,
    DocumentRef,
    ExtractedData,
    ExtractResponse,
    IndexedDocument,
    PageText,
    Quote,
    RiskReport,
    RiskResponse,
    Source,
    TimelineEvent,
    TimelineResponse,
    UploadResponse,
)
from .vector_store import CaseStore, Excerpt

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"
SAMPLE_PDF = ROOT / "samples" / "sample-commercial-lease.pdf"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("caselens")


def collect_evidence(
    store: CaseStore, case_number: int, excerpts: list[Excerpt], limit: int
) -> list[Evidence]:
    """Turn retrieved chunks into whole, numbered sentences of their pages.

    Chunks are cut by length, so they start and end mid-sentence. For every
    retrieved chunk we take the full page text and keep the complete sentences
    that overlap it. Sentences keep the retrieval order (best chunk first) and
    each appears once, even when overlapping chunks both contain it.
    """
    pages: dict[tuple[str, int], tuple[str, int]] = {}
    evidence: list[Evidence] = []
    seen: set[tuple[str, int, int]] = set()
    for ex in excerpts:
        key = (ex.filename, ex.page)
        if key not in pages:
            text = store.get_page(case_number, ex.filename, ex.page)
            pages[key] = (text, 0) if text is not None else (ex.text, ex.start)
        text, base = pages[key]
        start = ex.start - base
        for s in sentences_in_span(text, start, start + len(ex.text)):
            ident = (ex.filename, ex.page, s.start + base)
            if ident in seen:
                continue
            seen.add(ident)
            evidence.append(
                Evidence(
                    id=f"S{len(evidence) + 1}",
                    text=s.text,
                    filename=ex.filename,
                    page=ex.page,
                    start=s.start + base,
                )
            )
            if len(evidence) >= limit:
                return evidence
    return evidence


def finalize_quotes(store: CaseStore, case_number: int, chosen: list[Evidence]) -> list[Evidence]:
    """Add the sentence a quote depends on, then pass every quote through the guard."""
    pages: dict[tuple[str, int], str | None] = {}
    final: list[Evidence] = []
    for q in chosen:
        key = (q.filename, q.page)
        if key not in pages:
            pages[key] = store.get_page(case_number, q.filename, q.page)
        page = pages[key]
        if page is not None:
            q.start, q.text = with_context(page, q.start, q.text)
        if guard(q.text, page, q.start):
            final.append(q)
        else:
            log.error("verbatim guard rejected %s p%s offset %s", q.filename, q.page, q.start)

    # Context may have pulled in a sentence that was also chosen on its own:
    # drop a quote that lies inside another one (and exact duplicates).
    def inside(a: Evidence, b: Evidence) -> bool:
        return (a.filename, a.page) == (b.filename, b.page) and (
            b.start <= a.start and a.start + len(a.text) <= b.start + len(b.text)
        )

    kept: list[Evidence] = []
    for q in final:
        if any(inside(q, k) for k in kept):
            continue
        kept = [k for k in kept if not inside(k, q)] + [q]
    return kept


def build_sources(quotes: list[Evidence], excerpts: list[Excerpt]) -> list[Source]:
    """The retrieved chunk of every page the answer quotes, for context."""
    wanted = {(q.filename, q.page) for q in quotes}
    sources, seen = [], set()
    for e in excerpts:
        key = (e.filename, e.page)
        if key in wanted and key not in seen:
            seen.add(key)
            sources.append(Source(filename=e.filename, page=e.page, excerpt=e.text))
    return sources


def format_answer(quotes: list[Evidence]) -> str:
    return " ".join(f'"{q.text}" [{q.filename}, Page {q.page}]' for q in quotes)


def create_app(
    settings: Settings = default_settings,
    store: CaseStore | None = None,
    llm: LLM | None = None,
) -> FastAPI:
    """Build the app. Tests pass a fake `llm` and an in-memory `store`."""
    app = FastAPI(
        title="CaseLens AI",
        version=__version__,
        description=(
            "Strict, citation-grounded legal document assistant. Answers are made only of "
            "sentences copied verbatim from the uploaded documents, or 'not found'."
        ),
    )
    security.install(app, settings)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )

    if store is None:
        client = chromadb.PersistentClient(path=settings.chroma_path)
        store = CaseStore(client.get_or_create_collection(name=settings.collection_name))
    if llm is None and settings.groq_api_key:
        llm = GroqLLM(api_key=settings.groq_api_key, model=settings.llm_model)

    app.state.store = store
    app.state.llm = llm
    app.state.settings = settings

    # ---------- helpers ----------

    def answer_mode(request: Request) -> str:
        use_llm = settings.answer_mode != "extractive" and request.app.state.llm is not None
        return "llm" if use_llm else "extractive"

    def get_llm(request: Request) -> LLM:
        if request.app.state.llm is None:
            raise HTTPException(503, "GROQ_API_KEY is not set. Add it to your .env file.")
        return request.app.state.llm

    async def read_upload(file: UploadFile) -> tuple[str, list[str]]:
        """Validate an uploaded PDF and return (filename, page texts)."""
        filename = Path(file.filename or "").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(415, "Please upload a PDF file.")

        content = await file.read()
        if not content:
            raise HTTPException(400, "The uploaded file is empty.")
        if len(content) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
        return filename, parse_pdf(content)

    def parse_pdf(content: bytes) -> list[str]:
        try:
            pages = read_pdf_pages(content)
        except PDFError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not any(p.strip() for p in pages):
            raise HTTPException(
                422,
                "No text found in this PDF. It may be a scanned image (OCR is not supported yet).",
            )
        return pages

    def index_pages(store: CaseStore, case_number: int, filename: str, pages: list[str]):
        chunked = [
            chunk_spans(normalize_whitespace(p), settings.chunk_size, settings.chunk_overlap)
            for p in pages
        ]
        saved = store.index_document(case_number, filename, chunked)
        return UploadResponse(
            case_number=case_number,
            filename=filename,
            total_pages=len(pages),
            total_chunks_saved=saved,
        )

    def stored_pages(request: Request, ref: DocumentRef) -> list[tuple[int, str]]:
        pages = request.app.state.store.get_document_pages(ref.case_number, ref.filename)
        if not pages:
            raise HTTPException(404, f"'{ref.filename}' is not indexed in Case #{ref.case_number}.")
        return pages

    def run_json_task(request: Request, system: str, text: str) -> tuple[dict, bool]:
        """Send the (possibly truncated) document to the LLM in JSON mode."""
        limit = settings.max_analysis_chars
        truncated = len(text) > limit
        try:
            raw = get_llm(request).complete(system, text[:limit], json_mode=True)
            return parse_json(raw), truncated
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from exc

    def upload_pages(pages: list[str]) -> list[tuple[int, str]]:
        return [(i, normalize_whitespace(p)) for i, p in enumerate(pages, start=1)]

    # ---------- grounded analysis builders ----------

    def tasks_from(request: Request, pages: list[tuple[int, str]]) -> tuple[ExtractedData, bool]:
        data, truncated = run_json_task(request, EXTRACT_SYSTEM, build_document_text(pages))
        extracted = ExtractedData(**data)
        if settings.strict_analysis:  # a party the document never names is a hallucination
            extracted.parties = [p for p in extracted.parties if appears_in(p, pages)]
        return extracted, truncated

    def risks_from(request: Request, pages: list[tuple[int, str]]) -> tuple[RiskReport, bool, int]:
        data, truncated = run_json_task(request, RISK_SYSTEM, build_document_text(pages))
        report = RiskReport(**data)
        kept, dropped = [], 0
        for flag in report.red_flags:
            match = verify_quote(flag.quote, pages) if flag.quote else None
            if match:
                flag.quote, flag.page, flag.verified = match.text, match.page, True
            elif settings.strict_analysis:
                dropped += 1
                continue
            kept.append(flag)
        report.red_flags = kept
        return report, truncated, dropped

    def timeline_from(
        request: Request, pages: list[tuple[int, str]]
    ) -> tuple[list[TimelineEvent], bool, int]:
        data, truncated = run_json_task(request, TIMELINE_SYSTEM, build_document_text(pages))
        raw_events = data.get("events") if isinstance(data.get("events"), list) else []
        events, dropped = [], 0
        for raw in raw_events:
            if not isinstance(raw, dict):
                continue
            event = TimelineEvent(**raw)
            match = verify_quote(event.quote, pages) if event.quote else None
            if match:
                event.quote, event.page, event.verified = match.text, match.page, True
            elif settings.strict_analysis:
                dropped += 1
                continue
            events.append(event)
        # Exact dates first, in date order; undated events keep the model's order at the end.
        events.sort(key=lambda e: (e.date_iso is None, e.date_iso or ""))
        return events, truncated, dropped

    # ---------- system ----------

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health", tags=["system"])
    def health(request: Request):
        return {
            "status": "ok",
            "version": __version__,
            "llm_configured": request.app.state.llm is not None,
            "answer_mode": answer_mode(request),
            "strict_analysis": settings.strict_analysis,
            "auth_required": bool(settings.access_tokens),
            "chunks_indexed": request.app.state.store.collection.count(),
        }

    # ---------- documents ----------

    @app.post("/upload-document", response_model=UploadResponse, tags=["documents"])
    async def upload_document(
        request: Request,
        case_number: int = Query(ge=1),
        file: UploadFile = File(...),
    ):
        filename, pages = await read_upload(file)
        return index_pages(request.app.state.store, case_number, filename, pages)

    @app.post("/sample", response_model=UploadResponse, tags=["documents"])
    def load_sample(request: Request, case_number: int = Query(default=1, ge=1)):
        """Index the bundled sample contract, so anyone can try the app in one click."""
        pages = parse_pdf(SAMPLE_PDF.read_bytes())
        return index_pages(request.app.state.store, case_number, SAMPLE_PDF.name, pages)

    @app.get("/sample.pdf", include_in_schema=False)
    def download_sample():
        return FileResponse(SAMPLE_PDF, media_type="application/pdf", filename=SAMPLE_PDF.name)

    @app.get("/documents", response_model=list[IndexedDocument], tags=["documents"])
    def list_documents(request: Request, case_number: int | None = Query(default=None, ge=1)):
        return request.app.state.store.list_documents(case_number)

    @app.delete("/documents", response_model=DeleteResponse, tags=["documents"])
    def delete_document(
        request: Request, case_number: int = Query(ge=1), filename: str = Query(min_length=1)
    ):
        deleted = request.app.state.store.delete_document(case_number, filename)
        if not deleted:
            raise HTTPException(404, f"'{filename}' is not indexed in Case #{case_number}.")
        return DeleteResponse(case_number=case_number, filename=filename, chunks_deleted=deleted)

    @app.get("/documents/page", response_model=PageText, tags=["documents"])
    def get_page(
        request: Request,
        case_number: int = Query(ge=1),
        filename: str = Query(min_length=1),
        page: int = Query(ge=1),
    ):
        """Full text of one page, so the UI can show a quote in its context."""
        text = request.app.state.store.get_page(case_number, filename, page)
        if text is None:
            raise HTTPException(404, f"Page {page} of '{filename}' is not in Case #{case_number}.")
        return PageText(case_number=case_number, filename=filename, page=page, text=text)

    # ---------- question answering ----------

    @app.post("/ask", response_model=AskResponse, tags=["analysis"])
    def ask(request: Request, query: AskRequest):
        excerpts = request.app.state.store.search(
            query.case_number, query.question, settings.top_k, query.filename
        )
        if not excerpts:
            scope = f"'{query.filename}' in " if query.filename else ""
            raise HTTPException(
                404, f"No documents found for {scope}Case #{query.case_number}. Upload a PDF first."
            )

        store = request.app.state.store
        evidence = collect_evidence(
            store, query.case_number, excerpts, settings.max_evidence_sentences
        )
        mode = answer_mode(request)
        if mode == "llm":
            prompt = build_qa_prompt(query.question, evidence)
            try:
                raw = request.app.state.llm.complete(QA_SYSTEM, prompt, json_mode=True)
                chosen = parse_selected_ids(parse_json(raw), evidence)
            except LLMError as exc:
                raise HTTPException(502, str(exc)) from exc
        else:
            chosen = extractive_select(query.question, evidence, settings.max_answer_sentences)
        chosen = chosen[: settings.max_answer_sentences]
        chosen = finalize_quotes(store, query.case_number, chosen)

        return AskResponse(
            client=query.client_name,
            case_number=query.case_number,
            answer=format_answer(chosen) if chosen else NOT_FOUND_ANSWER,
            answered=bool(chosen),
            mode=mode,
            quotes=[
                Quote(id=q.id, text=q.text, filename=q.filename, page=q.page, start=q.start)
                for q in chosen
            ],
            sources=build_sources(chosen, excerpts),
        )

    # ---------- analysis of an indexed document ----------

    @app.post("/analyze/tasks", response_model=ExtractResponse, tags=["analysis"])
    def analyze_tasks(request: Request, ref: DocumentRef):
        extracted, truncated = tasks_from(request, stored_pages(request, ref))
        return ExtractResponse(filename=ref.filename, truncated=truncated, extracted_data=extracted)

    @app.post("/analyze/risks", response_model=RiskResponse, tags=["analysis"])
    def analyze_risk(request: Request, ref: DocumentRef):
        report, truncated, dropped = risks_from(request, stored_pages(request, ref))
        return RiskResponse(
            filename=ref.filename, truncated=truncated, risk_report=report, discarded=dropped
        )

    @app.post("/analyze/timeline", response_model=TimelineResponse, tags=["analysis"])
    def analyze_timeline(request: Request, ref: DocumentRef):
        events, truncated, dropped = timeline_from(request, stored_pages(request, ref))
        return TimelineResponse(
            case_number=ref.case_number,
            filename=ref.filename,
            truncated=truncated,
            events=events,
            discarded=dropped,
        )

    @app.post("/analyze/brief", response_model=BriefResponse, tags=["analysis"])
    def analyze_brief(request: Request, ref: DocumentRef):
        text = build_document_text(stored_pages(request, ref))
        data, truncated = run_json_task(request, BRIEF_SYSTEM, text)
        return BriefResponse(
            case_number=ref.case_number,
            filename=ref.filename,
            truncated=truncated,
            brief=ClientBrief(**data),
        )

    # ---------- analysis of an uploaded file (no indexing) ----------

    @app.post("/extract-tasks", response_model=ExtractResponse, tags=["analysis (upload)"])
    async def extract_tasks(request: Request, file: UploadFile = File(...)):
        filename, pages = await read_upload(file)
        extracted, truncated = tasks_from(request, upload_pages(pages))
        return ExtractResponse(filename=filename, truncated=truncated, extracted_data=extracted)

    @app.post("/analyze-risks", response_model=RiskResponse, tags=["analysis (upload)"])
    async def analyze_risks(request: Request, file: UploadFile = File(...)):
        filename, pages = await read_upload(file)
        report, truncated, dropped = risks_from(request, upload_pages(pages))
        return RiskResponse(
            filename=filename, truncated=truncated, risk_report=report, discarded=dropped
        )

    return app


app = create_app()
