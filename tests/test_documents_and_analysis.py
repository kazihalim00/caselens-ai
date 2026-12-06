import json

from tests.conftest import make_pdf, upload


def doc(case_number=101, filename="lease.pdf"):
    return {"case_number": case_number, "filename": filename}


# ---------- document management ----------


def test_delete_document_removes_only_that_file(client, lease_pdf):
    upload(client, lease_pdf, name="lease.pdf")
    upload(client, make_pdf(["Other file"]), name="other.pdf")
    res = client.delete("/documents", params={"case_number": 101, "filename": "lease.pdf"})
    assert res.status_code == 200
    assert res.json()["chunks_deleted"] >= 2
    names = [d["filename"] for d in client.get("/documents?case_number=101").json()]
    assert names == ["other.pdf"]


def test_delete_unknown_document_is_404(client):
    res = client.delete("/documents", params={"case_number": 1, "filename": "nope.pdf"})
    assert res.status_code == 404


def test_page_text_is_rebuilt_without_overlap_duplicates(client, store):
    long_page = " ".join(f"word{i}" for i in range(200))  # forces several overlapping chunks
    upload(client, make_pdf([long_page]), name="long.pdf")
    [(page, text)] = store.get_document_pages(101, "long.pdf")
    assert page == 1
    assert text.count("word150") == 1
    assert text.startswith("word0") and text.endswith("word199")


def test_sample_contract_loads_in_one_click(client):
    res = client.post("/sample?case_number=7")
    assert res.status_code == 200
    body = res.json()
    assert body["filename"] == "sample-commercial-lease.pdf"
    assert body["total_pages"] == 3
    assert client.get("/sample.pdf").headers["content-type"] == "application/pdf"


# ---------- ask ----------


def test_sources_include_the_excerpt_text(client, lease_pdf):
    upload(client, lease_pdf)
    body = client.post("/ask", json={"case_number": 101, "question": "monthly rent"}).json()
    assert "500 USD" in body["sources"][0]["excerpt"]


def test_ask_can_be_limited_to_one_document(client, llm, lease_pdf):
    upload(client, lease_pdf, name="lease.pdf")
    upload(client, make_pdf(["Employment contract salary 900 USD"]), name="job.pdf")
    client.post(
        "/ask",
        json={"case_number": 101, "question": "salary rent USD", "filename": "job.pdf"},
    )
    assert "500 USD" not in llm.calls[0]["user"]
    assert "900 USD" in llm.calls[0]["user"]


# ---------- analysis of indexed documents ----------


def test_analysis_needs_an_indexed_document(client):
    res = client.post("/analyze/timeline", json=doc(filename="missing.pdf"))
    assert res.status_code == 404


def test_analysis_sends_page_markers_to_the_model(client, llm, lease_pdf):
    upload(client, lease_pdf)
    llm.reply = "{}"
    client.post("/analyze/tasks", json=doc())
    sent = llm.calls[0]["user"]
    assert "[Page 1]" in sent and "[Page 2]" in sent
    assert llm.calls[0]["json_mode"] is True


def test_timeline_is_sorted_and_cleaned(client, llm, lease_pdf):
    upload(client, lease_pdf)
    llm.reply = json.dumps(
        {
            "events": [
                {
                    "date": "31 December 2027",
                    "date_iso": "2027-12-31",
                    "description": "Lease ends",
                    "page": "2",
                    "is_deadline": False,
                },
                {"date": "Monthly", "date_iso": None, "description": "Rent due", "page": 1},
                {
                    "date": "1 Jan 2026",
                    "date_iso": "2026-01-01",
                    "description": "Lease starts",
                    "page": 1,
                },
                "not an event",
            ]
        }
    )
    body = client.post("/analyze/timeline", json=doc()).json()
    assert [e["description"] for e in body["events"]] == ["Lease starts", "Lease ends", "Rent due"]
    assert body["events"][1]["page"] == 2


def test_timeline_survives_missing_events_key(client, llm, lease_pdf):
    upload(client, lease_pdf)
    llm.reply = json.dumps({"something": "else"})
    body = client.post("/analyze/timeline", json=doc()).json()
    assert body["events"] == []


def test_client_brief(client, llm, lease_pdf):
    upload(client, lease_pdf)
    llm.reply = json.dumps(
        {
            "document_type": "Lease",
            "plain_summary": "You rent an office.",
            "key_points": ["Rent is 500 USD"],
            "client_must_do": "Pay rent on the 1st",
            "watch_out_for": [],
        }
    )
    res = client.post("/analyze/brief", json=doc())
    assert res.status_code == 200
    brief = res.json()["brief"]
    assert brief["client_must_do"] == ["Pay rent on the 1st"]
    assert brief["document_type"] == "Lease"


def test_risks_on_indexed_document(client, llm, lease_pdf):
    upload(client, lease_pdf)
    llm.reply = json.dumps({"risk_level": "Medium", "red_flags": ["One-sided notice"]})
    body = client.post("/analyze/risks", json=doc()).json()
    assert body["risk_report"]["risk_level"] == "Medium"
    assert body["risk_report"]["red_flags"][0]["clause"] == "One-sided notice"
