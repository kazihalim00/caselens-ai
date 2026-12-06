import fastapi
import pydantic
import pymupdf
import os
import dotenv
import groq
import chromadb
import json
from fastapi.responses import FileResponse

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="legal_docs")
dotenv.load_dotenv()
client = groq.Groq(api_key=os.getenv("GROQ_API_KEY"))

app = fastapi.FastAPI()

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")
doc_store: dict[str, str] = {"text": ""}
class LegalQuery(pydantic.BaseModel):
    client_name:str
    question:str
    case_number:int




@app.post("/ask")
def ask_legal_ai(query: LegalQuery):
    if collection.count() == 0:
        return {"error": "No documents found. Please upload a PDF via /upload-document first."}

    results = collection.query(
        query_texts=[query.question],
        n_results=3,
        where={"case_number": query.case_number}
    )

    if not results["documents"][0]:
        return {"error": f"No documents uploaded for Case {query.case_number}."}

    context: str = ""
    sources = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        page_num = meta["page"]
        context += f"[Page {page_num}]: {doc}\n\n"
        sources.append(f"{meta['filename']} (Page {page_num})")

    prompt: str = f"""
    Document Excerpts:
    {context}

    Question: {query.question}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": "You are a strict legal assistant. Answer ONLY using the provided Document Excerpts. Always cite the page number (e.g., [Page 2]). If the answer is not in the excerpts, respond strictly with: 'This information is not found in the document.'"
            },
            {"role": "user", "content": prompt}
        ]
    )

    reply = response.choices[0].message.content
    final_sources = [] if "not found in the document" in reply.lower() else list(set(sources))

    return {
        "client": query.client_name,
        "case_number": query.case_number,
        "ai_reply": reply,
        "sources": final_sources
    }
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100):
    chunks = []
    start = 0
    while start < len(text):
        end: int = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap 
    return chunks
@app.post("/upload-document")
async def upload_legal_doc(case_number: int, file: fastapi.UploadFile = fastapi.File(...)):
    if not file.filename.endswith(".pdf"):
        return {"error": "Please upload a pdf file"}

    content = await file.read()
    pdf_doc = pymupdf.open(stream=content, filetype="pdf")

    chunk_id = 0
    for page_num, page in enumerate(pdf_doc, start=1):
        chunks = chunk_text(page.get_text())
        for chunk in chunks:
            if chunk.strip():
                collection.upsert(
                    documents=[chunk],
                    metadatas=[{
                        "page": page_num,
                        "filename": file.filename,
                        "case_number": case_number  # নতুন: কেস নম্বর সেভ হচ্ছে
                    }],
                    ids=[f"case_{case_number}_{file.filename}_{chunk_id}"]
                )
                chunk_id += 1

    return {
        "case_number": case_number,
        "filename": file.filename,
        "total_pages": len(pdf_doc),
        "total_chunks_saved": chunk_id
    }

@app.post("/extract-tasks")
async def extract_legal_tasks(file: fastapi.UploadFile = fastapi.File(...)):
    if not file.filename.endswith(".pdf"):
        return {"error": "Please upload a pdf file"}

    content = await file.read()
    pdf_doc = pymupdf.open(stream=content, filetype="pdf")
    full_text = "".join([page.get_text() for page in pdf_doc])

    system_prompt = """
    You are a legal data extraction assistant.
    Extract information from the document and return ONLY a valid JSON object with these exact keys:
    - "parties": list of people or organizations mentioned
    - "deadlines": list of dates or deadlines mentioned
    - "action_items": list of key tasks, obligations, or goals
    - "summary": a short 2-sentence summary
    If any field is not found in the document, return an empty list [].
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_text[:8000]}
        ]
    )

    extracted_data = json.loads(response.choices[0].message.content)
    return {
        "filename": file.filename,
        "extracted_data": extracted_data
    }

@app.post("/analyze-risks")
async def analyze_contract_risks(file: fastapi.UploadFile = fastapi.File(...)):
    if not file.filename.endswith(".pdf"):
        return {"error": "Please upload a valid PDF file."}

    content = await file.read()
    pdf_doc = pymupdf.open(stream=content, filetype="pdf")
    full_text = "".join([page.get_text() for page in pdf_doc])

    system_prompt = """
    You are a senior legal risk analyst. Analyze the provided document and return ONLY a valid JSON object with these exact keys:
    - "risk_level": "Low", "Medium", or "High"
    - "red_flags": list of objects, each with "clause" and "reason" explaining potential legal or operational risks
    - "missing_clauses": list of important standard protections or details that are missing
    - "recommendation": a concise 1-2 sentence action plan for the lawyer
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_text[:8000]}
        ]
    )

    risk_report = json.loads(response.choices[0].message.content)
    return {
        "filename": file.filename,
        "risk_report": risk_report
    }