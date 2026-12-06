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
from .pdf import PDFError, chunk_text, normalize_whitespace, read_pdf_pages
from .prompts import EXTRACT_SYSTEM, NOT_FOUND_ANSWER, QA_SYSTEM, RISK_SYSTEM, build_qa_prompt
from .schemas import (
    AskRequest,
    AskResponse,
    ExtractedData,
    ExtractResponse,
    IndexedDocument,
    RiskReport,
    RiskResponse,
    Source,
    UploadResponse,
)
from .vector_store import CaseStore, Excerpt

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
            sources.append(Source(filename=e.filename, page=e.page))
    return sources


STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(
    settings: Settings = default_settings,
    store: CaseStore | None = None,
    llm: LLM | None = None,
) -> FastAPI:
    """Build the app. Tests pass a fake `llm` and an in-memory `store`."""
    app = FastAPI(
        title="CaseLens AI",
        version=__version__,
        description="Citation-grounded Q&A, task extraction and risk review for legal PDFs.",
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

        try:
            pages = read_pdf_pages(content)
        except PDFError as exc:
            raise HTTPException(400, str(exc)) from exc

        if not any(p.strip() for p in pages):
            raise HTTPException(
                422,
                "No text found in this PDF. It may be a scanned image (OCR is not supported yet).",
            )
        return filename, pages

    def run_json_task(request: Request, system: str, pages: list[str]) -> tuple[dict, bool]:
        """Send the (possibly truncated) document to the LLM in JSON mode."""
        full_text = normalize_whitespace(" ".join(pages))
        limit = settings.max_analysis_chars
        truncated = len(full_text) > limit
        try:
            raw = get_llm(request).complete(system, full_text[:limit], json_mode=True)
            return parse_json(raw), truncated
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from exc

    # ---------- routes ----------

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

    @app.post("/upload-document", response_model=UploadResponse, tags=["documents"])
    async def upload_document(
        request: Request,
        case_number: int = Query(ge=1),
        file: UploadFile = File(...),
    ):
        filename, pages = await read_upload(file)
        chunked_pages = [
            chunk_text(normalize_whitespace(p), settings.chunk_size, settings.chunk_overlap)
            for p in pages
        ]
        saved = request.app.state.store.index_document(case_number, filename, chunked_pages)
        return UploadResponse(
            case_number=case_number,
            filename=filename,
            total_pages=len(pages),
            total_chunks_saved=saved,
        )

    @app.get("/documents", response_model=list[IndexedDocument], tags=["documents"])
    def list_documents(request: Request, case_number: int | None = Query(default=None, ge=1)):
        return request.app.state.store.list_documents(case_number)

    @app.post("/ask", response_model=AskResponse, tags=["analysis"])
    def ask(request: Request, query: AskRequest):
        excerpts = request.app.state.store.search(query.case_number, query.question, settings.top_k)
        if not excerpts:
            raise HTTPException(
                404, f"No documents uploaded for Case #{query.case_number}. Upload a PDF first."
            )

        prompt = build_qa_prompt(query.question, [(e.page, e.text) for e in excerpts])
        try:
            answer = get_llm(request).complete(QA_SYSTEM, prompt).strip()
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from exc

        answered = NOT_FOUND_ANSWER.lower().rstrip(".") not in answer.lower()
        sources = build_sources(answer, excerpts) if answered else []

        return AskResponse(
            client=query.client_name,
            case_number=query.case_number,
            answer=answer,
            answered=answered,
            sources=sources,
        )

    @app.post("/extract-tasks", response_model=ExtractResponse, tags=["analysis"])
    async def extract_tasks(request: Request, file: UploadFile = File(...)):
        filename, pages = await read_upload(file)
        data, truncated = run_json_task(request, EXTRACT_SYSTEM, pages)
        return ExtractResponse(
            filename=filename, truncated=truncated, extracted_data=ExtractedData(**data)
        )

    @app.post("/analyze-risks", response_model=RiskResponse, tags=["analysis"])
    async def analyze_risks(request: Request, file: UploadFile = File(...)):
        filename, pages = await read_upload(file)
        data, truncated = run_json_task(request, RISK_SYSTEM, pages)
        return RiskResponse(filename=filename, truncated=truncated, risk_report=RiskReport(**data))

    return app


app = create_app()
