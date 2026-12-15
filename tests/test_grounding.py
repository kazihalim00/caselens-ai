from app.grounding import (
    BM25,
    Evidence,
    extractive_select,
    parse_selected_ids,
    reciprocal_rank_fusion,
    split_sentences,
    verify_quote,
)

LEGAL = (
    "3. RENT 3.1 The Tenant shall pay BDT 350,000 to Brightstone Properties Ltd. on the 5th day. "
    "3.2 Rent increases by 10% under Sec. 4 of the Act. "
    "The Landlord may end this Agreement under Clause 9. The Tenant may not sub-let; "
    "the Landlord may transfer the lease."
)


def test_sentences_are_exact_slices_of_the_page():
    for s in split_sentences(LEGAL):
        assert LEGAL[s.start : s.end] == s.text


def test_legal_abbreviations_and_clause_numbers_do_not_split():
    texts = [s.text for s in split_sentences(LEGAL)]
    assert texts[0].startswith("3. RENT 3.1 The Tenant") and texts[0].endswith("5th day.")
    assert texts[1] == "3.2 Rent increases by 10% under Sec. 4 of the Act."
    assert texts[2] == "The Landlord may end this Agreement under Clause 9."
    assert texts[3] == "The Tenant may not sub-let;"


def test_verify_quote_returns_document_text_only():
    pages = [(1, "Intro."), (2, "The Tenant shall pay a “late fee” of 2% — each month.")]
    match = verify_quote('the tenant shall pay a "late fee" of 2% - each month.', pages)
    assert match.page == 2
    assert match.text == "The Tenant shall pay a “late fee” of 2% — each month"
    assert verify_quote("The Tenant shall pay a penalty of 5%", pages) is None
    assert verify_quote("", pages) is None


def test_parse_selected_ids_ignores_unknown_ids_and_keeps_document_order():
    ev = [
        Evidence("S1", "b", "a.pdf", 2, 0),
        Evidence("S2", "a", "a.pdf", 1, 10),
    ]
    picked = parse_selected_ids({"answerable": True, "sentence_ids": ["S1", "s2", "S7", 3]}, ev)
    assert [e.id for e in picked] == ["S2", "S1"]
    assert parse_selected_ids({"answerable": False, "sentence_ids": ["S1"]}, ev) == []


def test_extractive_select_is_strict():
    ev = [
        Evidence("S1", "The monthly rent is BDT 350,000.", "a.pdf", 1, 0),
        Evidence("S2", "The Tenant must insure the Premises.", "a.pdf", 1, 40),
    ]
    assert [e.id for e in extractive_select("What is the monthly rent?", ev)] == ["S1"]
    assert extractive_select("Who is the presiding judge?", ev) == []
    assert extractive_select("what is it?", ev) == []  # no content words


def test_bm25_prefers_exact_terms():
    scores = BM25(["clause 9.2 termination notice", "rent payment schedule"]).scores("clause 9.2")
    assert scores[0] > scores[1] == 0


def test_rrf_merges_rankings():
    assert reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]])[0] == "a"


def test_sentence_that_leans_on_the_previous_one_gets_its_context():
    from app.grounding import guard, split_sentences, with_context

    page = "The Tenant may sub-let with consent. However, consent may be refused for any reason."
    second = split_sentences(page)[1]
    start, text = with_context(page, second.start, second.text)
    assert start == 0 and text == page
    assert guard(text, page, start)


def test_independent_sentence_is_not_extended():
    from app.grounding import split_sentences, with_context

    page = "Rent is due monthly. The deposit is BDT 10,000."
    second = split_sentences(page)[1]
    assert with_context(page, second.start, second.text) == (second.start, second.text)


def test_guard_rejects_anything_that_is_not_the_page_text():
    from app.grounding import guard

    page = "The rent is BDT 500."
    assert guard("rent is BDT 500", page, 4)
    assert not guard("rent is BDT 900", page, 4)
    assert not guard("rent is BDT 500", page, 0)  # right words, wrong place
    assert not guard("rent", None, 0)
    assert not guard("", page, 0)
