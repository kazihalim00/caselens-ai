import json

from app.prompts import NOT_FOUND_ANSWER
from tests.conftest import make_pdf, upload

# ---------- upload ----------


def test_upload_indexes_pdf(client, lease_pdf):
    res = upload(client, lease_pdf)
    assert res.status_code == 200
    body = res.json()
    assert body["total_pages"] == 2
    assert body["total_chunks_saved"] >= 2
    assert body["case_number"] == 101


def test_reupload_replaces_old_chunks(client, store, lease_pdf):
    upload(client, lease_pdf)
    first = store.collection.count()
    upload(client, make_pdf(["Short replacement document."]))
    assert store.collection.count() < first
    docs = client.get("/documents?case_number=101").json()
    assert docs == [{"case_number": 101, "filename": "lease.pdf", "pages": 1, "chunks": 1}]


def test_same_file_in_two_cases_is_kept_separately(client, lease_pdf):
    upload(client, lease_pdf, case_number=101)
    upload(client, lease_pdf, case_number=202)
    cases = {d["case_number"] for d in client.get("/documents").json()}
    assert cases == {101, 202}


def test_upload_rejects_non_pdf(client):
    res = client.post(
        "/upload-document?case_number=1", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert res.status_code == 415


def test_upload_rejects_corrupt_pdf(client):
    res = upload(client, b"%PDF-1.4 garbage")
    assert res.status_code == 400


def test_upload_rejects_pdf_without_text(client):
    res = upload(client, make_pdf([""]))
    assert res.status_code == 422


def test_upload_requires_valid_case_number(client, lease_pdf):
    res = client.post(
        "/upload-document?case_number=0", files={"file": ("a.pdf", lease_pdf, "application/pdf")}
    )
    assert res.status_code == 422


# ---------- ask ----------


def test_ask_returns_verbatim_quotes_with_citations(client, llm, lease_pdf):
    upload(client, lease_pdf)
    res = client.post("/ask", json={"case_number": 101, "question": "What is the monthly rent?"})
    assert res.status_code == 200
    body = res.json()
    assert body["answered"] is True
    assert body["mode"] == "llm"
    [quote] = body["quotes"]
    assert quote["text"] == "The monthly rent is 500 USD, payable on the first day of each month."
    assert (quote["filename"], quote["page"]) == ("lease.pdf", 1)
    assert body["answer"] == f'"{quote["text"]}" [lease.pdf, Page 1]'
    assert ("lease.pdf", 1) in {(s["filename"], s["page"]) for s in body["sources"]}
    # The model sees numbered sentences and must answer in JSON with ids only
    assert llm.calls[0]["json_mode"] is True
    assert "(lease.pdf, Page 1)" in llm.calls[0]["user"]
    assert "What is the monthly rent?" in llm.calls[0]["user"]


def test_every_quote_is_exact_document_text(client, store, llm, lease_pdf):
    upload(client, lease_pdf)
    llm.reply = llm.select("notice", "ends on")
    body = client.post(
        "/ask", json={"case_number": 101, "question": "How and when does the lease end?"}
    ).json()
    assert len(body["quotes"]) == 2
    for q in body["quotes"]:
        page = store.get_page(101, q["filename"], q["page"])
        assert page[q["start"] : q["start"] + len(q["text"])] == q["text"]


def test_model_cannot_inject_its_own_text(client, llm, lease_pdf):
    upload(client, lease_pdf)
    llm.reply = json.dumps(
        {"answerable": True, "sentence_ids": ["S99", "The rent is 9,000 USD"], "answer": "9,000"}
    )
    body = client.post("/ask", json={"case_number": 101, "question": "What is the rent?"}).json()
    assert body["answered"] is False
    assert body["quotes"] == [] and body["sources"] == []
    assert "9,000" not in body["answer"]


def test_sources_only_list_quoted_pages(client, llm, lease_pdf):
    upload(client, lease_pdf)
    llm.reply = llm.select("60 days written notice")
    body = client.post(
        "/ask", json={"case_number": 101, "question": "notice period rent termination"}
    ).json()
    assert [(s["filename"], s["page"]) for s in body["sources"]] == [("lease.pdf", 2)]


def test_ask_only_searches_the_requested_case(client, llm, lease_pdf):
    upload(client, lease_pdf, case_number=101)
    upload(client, make_pdf(["Unrelated employment contract for case two."]), 202, "job.pdf")
    client.post("/ask", json={"case_number": 202, "question": "What is the rent?"})
    prompt = llm.calls[0]["user"]
    assert "employment contract" in prompt
    assert "500 USD" not in prompt


def test_ask_abstains_and_hides_sources(client, llm, lease_pdf):
    upload(client, lease_pdf)
    llm.reply = json.dumps({"answerable": False, "sentence_ids": []})
    body = client.post("/ask", json={"case_number": 101, "question": "Who is the judge?"}).json()
    assert body["answered"] is False
    assert body["answer"] == NOT_FOUND_ANSWER
    assert body["sources"] == [] and body["quotes"] == []


def test_ask_with_invalid_model_json_is_502(client, llm, lease_pdf):
    upload(client, lease_pdf)
    llm.reply = "The rent is 500 USD."
    res = client.post("/ask", json={"case_number": 101, "question": "What is the rent?"})
    assert res.status_code == 502


def test_ask_unknown_case_returns_404_without_calling_llm(client, llm):
    res = client.post("/ask", json={"case_number": 999, "question": "What is the rent?"})
    assert res.status_code == 404
    assert llm.calls == []


def test_ask_validates_input(client):
    assert client.post("/ask", json={"case_number": 1, "question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "missing case"}).status_code == 422


# ---------- structured extraction ----------


def test_extract_tasks_returns_structured_json(client, llm, lease_pdf):
    llm.reply = json.dumps(
        {
            "parties": ["Alpha Holdings Ltd", "Rahim Uddin"],
            "deadlines": ["31 December 2027"],
            "action_items": ["Pay rent monthly"],
            "summary": "A lease.",
        }
    )
    res = client.post("/extract-tasks", files={"file": ("lease.pdf", lease_pdf, "application/pdf")})
    assert res.status_code == 200
    body = res.json()
    assert body["extracted_data"]["parties"] == ["Alpha Holdings Ltd", "Rahim Uddin"]
    assert body["truncated"] is False
    assert llm.calls[0]["json_mode"] is True


def test_extract_tasks_tolerates_imperfect_llm_json(client, llm, lease_pdf):
    llm.reply = json.dumps({"parties": "Alpha Holdings Ltd", "deadlines": [{"date": "2027-12-31"}]})
    body = client.post(
        "/extract-tasks", files={"file": ("lease.pdf", lease_pdf, "application/pdf")}
    ).json()
    assert body["extracted_data"]["parties"] == ["Alpha Holdings Ltd"]
    assert body["extracted_data"]["deadlines"] == ["date: 2027-12-31"]
    assert body["extracted_data"]["action_items"] == []


def test_invalid_llm_json_returns_502(client, llm, lease_pdf):
    llm.reply = "Sure! Here is the JSON you asked for..."
    res = client.post("/extract-tasks", files={"file": ("lease.pdf", lease_pdf, "application/pdf")})
    assert res.status_code == 502


def test_long_documents_are_flagged_as_truncated(store, llm):
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    small = TestClient(
        create_app(Settings(groq_api_key="k", max_analysis_chars=50), store=store, llm=llm)
    )
    llm.reply = "{}"
    pdf = make_pdf(["word " * 200])
    body = small.post("/extract-tasks", files={"file": ("a.pdf", pdf, "application/pdf")}).json()
    assert body["truncated"] is True
    assert len(llm.calls[0]["user"]) == 50


def test_analyze_risks_normalizes_risk_level(client, llm, lease_pdf):
    llm.reply = json.dumps(
        {
            "risk_level": "high",
            "red_flags": [
                {
                    "clause": "Termination",
                    "quote": "the tenant must give 60 days written notice",
                    "reason": "Only tenant must give notice",
                },
                {"clause": "Invented", "quote": "Landlord may evict at will", "reason": "x"},
            ],
            "missing_clauses": ["Dispute resolution"],
            "recommendation": "Add a mutual notice period.",
        }
    )
    body = client.post(
        "/analyze-risks", files={"file": ("lease.pdf", lease_pdf, "application/pdf")}
    ).json()
    assert body["risk_report"]["risk_level"] == "High"
    [flag] = body["risk_report"]["red_flags"]  # the invented quote was dropped
    assert flag["clause"] == "Termination"
    assert flag["quote"] == "The tenant must give 60 days written notice"  # document's own case
    assert flag["page"] == 2 and flag["verified"] is True
    assert body["discarded"] == 1


# ---------- system ----------


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is True


def test_without_api_key_ask_falls_back_to_keyword_extraction(store, lease_pdf):
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    no_key = TestClient(create_app(Settings(groq_api_key=None), store=store, llm=None))
    upload(no_key, lease_pdf)
    body = no_key.post("/ask", json={"case_number": 101, "question": "monthly rent?"}).json()
    assert body["mode"] == "extractive"
    assert body["answered"] is True
    assert body["quotes"][0]["text"].startswith("The monthly rent is 500 USD")

    body = no_key.post("/ask", json={"case_number": 101, "question": "Who is the judge?"}).json()
    assert body["answered"] is False

    res = no_key.post("/analyze/brief", json={"case_number": 101, "filename": "lease.pdf"})
    assert res.status_code == 503
    assert "GROQ_API_KEY" in res.json()["detail"]


def test_frontend_is_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "CaseLens" in res.text


def test_dependent_sentence_is_quoted_with_its_context(client, llm):
    pdf = make_pdf(
        ["The Tenant may sub-let with written consent. However, consent may be refused."]
    )
    upload(client, pdf, name="lease2.pdf")
    llm.reply = llm.select("However, consent")
    body = client.post(
        "/ask", json={"case_number": 101, "question": "Can consent be refused?"}
    ).json()
    [quote] = body["quotes"]
    assert quote["text"].startswith("The Tenant may sub-let")
    assert quote["text"].endswith("consent may be refused.")


def test_context_and_its_sentence_are_not_quoted_twice(client, llm):
    pdf = make_pdf(
        ["The Tenant may sub-let with written consent. However, consent may be refused."]
    )
    upload(client, pdf, name="lease2.pdf")
    llm.reply = llm.select("sub-let", "However, consent")
    body = client.post(
        "/ask", json={"case_number": 101, "question": "Can the tenant sub-let?"}
    ).json()
    assert len(body["quotes"]) == 1
