"""CaseLens AI HTTP API.

Run locally:  uvicorn app.main:app --reload --port 8001
Docs:         http://127.0.0.1:8001/docs
"""

import re
from pathlib import Path

import chromadb
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from . import __version__
from .config import Settings
from .config import settings as default_settings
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

CITATION_RE = re.compile(r"page\s*(\d+)", re.IGNORECASE)


def build_sources(answer: str, excerpts: list[Excerpt]) -> list[Source]:
    """Return the retrieved chunks the answer actually cites ([Page N]).

    If the model cited nothing we recognise, fall back to every retrieved chunk,
    so the user can still check where the answer came from.
    """
    cited = {int(n) for n in CITATION_RE.findall(answer)}
    chosen = [e for e in excerpts if e.page in cited] or excerpts
    sources, seen = [], set()
    for e in chosen:  # keep retrieval order, drop duplicates
        if (e.filename, e.page) not in seen:
            seen.add((e.filename, e.page))
            sources.append(Source(filename=e.filename, page=e.page, excerpt=e.text))
    return sources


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
            "Citation-grounded Q&A, task extraction, risk review, case timelines "
            "and plain-English client briefs for legal PDFs."
        ),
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

    def upload_text(pages: list[str]) -> str:
        return build_document_text(
            [(i, normalize_whitespace(p)) for i, p in enumerate(pages, start=1)]
        )

    # ---------- system ----------

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health", tags=["system"])
    def health(request: Request):
        return {
            "status": "ok",
            "version": __version__,
            "llm_configured": request.app.state.llm is not None,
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

        prompt = build_qa_prompt(query.question, [(e.page, e.text) for e in excerpts])
        try:
            answer = get_llm(request).complete(QA_SYSTEM, prompt).strip()
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from exc

        answered = NOT_FOUND_ANSWER.lower().rstrip(".") not in answer.lower()
        return AskResponse(
            client=query.client_name,
            case_number=query.case_number,
            answer=answer,
            answered=answered,
            sources=build_sources(answer, excerpts) if answered else [],
        )

    # ---------- analysis of an indexed document ----------

    @app.post("/analyze/tasks", response_model=ExtractResponse, tags=["analysis"])
    def analyze_tasks(request: Request, ref: DocumentRef):
        text = build_document_text(stored_pages(request, ref))
        data, truncated = run_json_task(request, EXTRACT_SYSTEM, text)
        return ExtractResponse(
            filename=ref.filename, truncated=truncated, extracted_data=ExtractedData(**data)
        )

    @app.post("/analyze/risks", response_model=RiskResponse, tags=["analysis"])
    def analyze_risk(request: Request, ref: DocumentRef):
        text = build_document_text(stored_pages(request, ref))
        data, truncated = run_json_task(request, RISK_SYSTEM, text)
        return RiskResponse(
            filename=ref.filename, truncated=truncated, risk_report=RiskReport(**data)
        )

    @app.post("/analyze/timeline", response_model=TimelineResponse, tags=["analysis"])
    def analyze_timeline(request: Request, ref: DocumentRef):
        text = build_document_text(stored_pages(request, ref))
        data, truncated = run_json_task(request, TIMELINE_SYSTEM, text)
        raw_events = data.get("events") if isinstance(data.get("events"), list) else []
        events = [TimelineEvent(**e) for e in raw_events if isinstance(e, dict)]
        # Exact dates first, in date order; undated events keep the model's order at the end.
        events.sort(key=lambda e: (e.date_iso is None, e.date_iso or ""))
        return TimelineResponse(
            case_number=ref.case_number, filename=ref.filename, truncated=truncated, events=events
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
        data, truncated = run_json_task(request, EXTRACT_SYSTEM, upload_text(pages))
        return ExtractResponse(
            filename=filename, truncated=truncated, extracted_data=ExtractedData(**data)
        )

    @app.post("/analyze-risks", response_model=RiskResponse, tags=["analysis (upload)"])
    async def analyze_risks(request: Request, file: UploadFile = File(...)):
        filename, pages = await read_upload(file)
        data, truncated = run_json_task(request, RISK_SYSTEM, upload_text(pages))
        return RiskResponse(filename=filename, truncated=truncated, risk_report=RiskReport(**data))

    return app


app = create_app()
