"""Strict grounding: answers are made only of sentences copied from the documents.

The language model never writes the answer. It only *chooses* which numbered
sentences from the retrieved pages answer the question. The server then returns
those sentences exactly as they appear in the document, so every word of an
answer can be found in the uploaded file. If nothing answers the question, the
answer is "not found".

The same module verifies quotes that the model gives in structured analyses
(timeline, risk review): a quote is kept only if it really occurs in the
document, and the text shown to the user is always the document's own text.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

# Abbreviations that end with a period but do not end a sentence.
_ABBREVIATIONS = set(
    (
        "no nos sec secs art arts cl para paras ch vol pp p ltd co corp inc plc llc llp "
        "pvt bros dept govt mr mrs ms dr prof hon sr jr st adv esq vs v etc e.g i.e viz "
        "cf approx est fig ref rs tk jan feb mar apr jun jul aug sep sept oct nov dec u.s "
        "u.k u.a.e a.m p.m "
    ).split()
)

_STOPWORDS = set(
    (
        "a an the and or but if then of to in on at by for with from as is are was were "
        "be been being it its this that these those there their they them he she his her "
        "we our you your i me my what which who whom whose when where why how do does did "
        "can could should would will shall may might must has have had not no any all "
        "about into under over per than so such also tell say says said document "
        "documents contract agreement please "
    ).split()
)

_SENTENCE_END = re.compile(r"[.!?;](?:[\"'”’)\]]*)\s+")
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


@dataclass
class Sentence:
    """One sentence of a page, with its position in the page text."""

    text: str
    start: int
    end: int


@dataclass
class Evidence:
    """A numbered sentence offered to the model as a possible answer."""

    id: str
    text: str
    filename: str
    page: int
    start: int
    score: float = 0.0


@dataclass
class VerifiedQuote:
    text: str  # always the document's own text
    page: int
    start: int


# ---------- text helpers ----------


# A few legal synonyms, folded to one form, so keyword matching survives wording changes.
_SYNONYMS = dict(
    pair.split(":")
    for pair in (
        "terminate:end termination:end terminated:end expire:end expiry:end expiration:end "
        "cancel:end cancellation:end payable:pay payment:pay paid:pay fee:charge fees:charge "
        "penalty:charge lessor:landlord lessee:tenant laws:law jurisdiction:law"
    ).split()
)
_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "edly", "ed", "es", "s", "ly")


def tokenize(text: str) -> list[str]:
    # "sub-let" and "sublet" are the same word
    return _TOKEN.findall(re.sub(r"(?<=[a-z])-(?=[a-z])", "", text.lower()))


def _stem(token: str) -> str:
    token = _SYNONYMS.get(token, token)
    if token.isdigit() or len(token) <= 4:
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def content_tokens(text: str) -> list[str]:
    return [_stem(t) for t in tokenize(text) if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())]


def split_sentences(text: str) -> list[Sentence]:
    """Split page text into sentences without changing a single character.

    `text[s.start:s.end] == s.text` always holds. A period after a known
    abbreviation ("Ltd.", "Sec.", "No.") or after a bare clause number ("3.")
    does not end a sentence. Semicolons do, because long legal clauses are
    usually lists of obligations separated by semicolons.
    """
    sentences: list[Sentence] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        before = text[start : match.start() + 1]
        last_word = before.rstrip(".!?;").rsplit(maxsplit=1)[-1] if before.strip() else ""
        is_label = len(before.split()) == 1 and re.fullmatch(
            r"\(?([0-9]{1,3}(\.[0-9]+)*|[ivxlc]{1,4}|[A-Za-z])\)?", last_word, re.IGNORECASE
        )  # "3." or "(iv)." alone at the start of a fragment is a clause number
        if match.group(0)[0] == "." and (
            last_word.lower().strip("(\"'“") in _ABBREVIATIONS
            or is_label
            or re.fullmatch(r"[A-Z]", last_word)  # an initial, as in "J. Smith"
        ):
            continue
        _append(sentences, text, start, match.start() + len(match.group(0).rstrip()))
        start = end
    _append(sentences, text, start, len(text))
    return sentences


def _append(sentences: list[Sentence], text: str, start: int, end: int) -> None:
    piece = text[start:end]
    stripped = piece.strip()
    if not stripped:
        return
    lead = len(piece) - len(piece.lstrip())
    s = start + lead
    sentences.append(Sentence(text=stripped, start=s, end=s + len(stripped)))


# ---------- BM25 ----------


class BM25:
    """Small Okapi BM25 over a list of texts (exact words, clause numbers, names)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(content_tokens(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        terms = set(content_tokens(query))
        out = []
        for doc, length in zip(self.docs, self.lengths, strict=True):
            s = 0.0
            for t in terms:
                f = doc.get(t, 0)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * length / (self.avg or 1))
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Merge several ranked id lists into one (standard RRF)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda key: -scores[key])


# ---------- evidence building ----------


def sentences_in_span(page_text: str, start: int, end: int) -> list[Sentence]:
    """Whole sentences of the page that overlap the character span [start, end)."""
    return [s for s in split_sentences(page_text) if s.end > start and s.start < end]


def _coverage(q_terms: set[str], text: str, idf: dict[str, float]) -> float:
    """Share of the question's meaning (IDF-weighted words) found in `text`."""
    total = sum(idf.get(t, 1.0) for t in q_terms)
    found = sum(idf.get(t, 1.0) for t in q_terms & set(content_tokens(text)))
    return found / total if total else 0.0


def rank_evidence(question: str, evidence: list[Evidence]) -> list[Evidence]:
    """Score sentences against the question: BM25 plus IDF-weighted coverage.

    Coverage is weighted by rarity, so a sentence that contains the rare words
    of the question ("sublet", "deposit") beats one that only repeats common
    words ("tenant", "landlord").
    """
    if not evidence:
        return []
    bm25 = BM25([e.text for e in evidence])
    q_terms = set(content_tokens(question))
    for e, s in zip(evidence, bm25.scores(question), strict=True):
        e.score = round(s + 3.0 * _coverage(q_terms, e.text, bm25.idf), 4)
    return evidence


def extractive_select(
    question: str, evidence: list[Evidence], max_sentences: int = 3, min_coverage: float = 0.6
) -> list[Evidence]:
    """Answer without a language model: the best matching sentences, or nothing.

    A sentence qualifies only if it covers at least `min_coverage` of the
    question's IDF-weighted content words. This is deliberately strict, so a
    weak match becomes "not found" instead of a misleading quote.
    """
    q_terms = set(content_tokens(question))
    if not q_terms or not evidence:
        return []
    idf = BM25([e.text for e in evidence]).idf
    ranked = sorted(rank_evidence(question, list(evidence)), key=lambda e: -e.score)
    chosen = [e for e in ranked if _coverage(q_terms, e.text, idf) >= min_coverage]
    if not chosen:
        return []
    best = chosen[0].score
    # Keep only sentences nearly as good as the best one: fewer, sharper quotes.
    return [e for e in chosen if e.score >= 0.8 * best][:max_sentences]


def parse_selected_ids(data: dict, evidence: list[Evidence]) -> list[Evidence]:
    """Keep only ids the model was actually given, in document order."""
    if not data.get("answerable", True):
        return []
    raw = data.get("sentence_ids") or data.get("ids") or []
    if not isinstance(raw, list):
        raw = [raw]
    by_id = {e.id.upper(): e for e in evidence}
    picked: dict[str, Evidence] = {}
    for item in raw:
        key = str(item).strip().strip("[]").upper()
        if key.isdigit():
            key = f"S{key}"
        if key in by_id:
            picked[key] = by_id[key]
    return sorted(picked.values(), key=lambda e: (e.filename, e.page, e.start))


# ---------- context and the verbatim guard ----------

# A sentence that starts with one of these leans on the sentence before it
# ("However, ..." means nothing alone), so the previous sentence is quoted too.
_LEANS_ON_PREVIOUS = re.compile(
    r"^(however|therefore|thus|hence|accordingly|consequently|provided(?: that)?|but|"
    r"such|this|these|that|those|in that case|in such (?:a )?case|in addition|also|"
    r"furthermore|moreover|notwithstanding|subject to the above|otherwise|thereafter|"
    r"it|they)\b",
    re.IGNORECASE,
)


def with_context(page_text: str, start: int, text: str) -> tuple[int, str]:
    """Extend a sentence backwards while it depends on the one before it.

    Returns (start, text) of an exact slice of the page. At most two earlier
    sentences are added, so a quote never grows into a whole page.
    """
    sentences = split_sentences(page_text)
    index = next((i for i, s in enumerate(sentences) if s.start == start), None)
    if index is None:
        return start, text
    first = index
    while first > 0 and index - first < 2 and _LEANS_ON_PREVIOUS.match(sentences[first].text):
        first -= 1
    if first == index:
        return start, text
    new_start = sentences[first].start
    end = start + len(text)
    return new_start, page_text[new_start:end]


def guard(quote_text: str, page_text: str | None, start: int) -> bool:
    """The verbatim guard: a quote is shown only if it is the page text at `start`.

    The answer pipeline cuts quotes out of the page, so a correct pipeline
    always passes. The guard is the last check before anything is returned,
    so "every shown quote is exact document text" is a checked property, not
    a hope; a quote that fails is dropped and, if none survive, the answer is
    "not found".
    """
    if not quote_text.strip() or page_text is None or start < 0:
        return False
    return page_text[start : start + len(quote_text)] == quote_text


# ---------- quote verification ----------

_TRANSLATE = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})


def _fold(text: str) -> str:
    """Case/quote-insensitive form that keeps one output char per input char."""
    out = []
    for ch in text.translate(_TRANSLATE):
        low = ch.lower()
        out.append(low if len(low) == 1 else ch)
    return "".join(out)


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verify_quote(quote: str, pages: list[tuple[int, str]]) -> VerifiedQuote | None:
    """Find `quote` in the document. Returns the document's own text, or None.

    Matching ignores case, curly-vs-straight quotes, dash style and extra
    whitespace, and also tolerates a trailing period or surrounding quote marks
    the model may add. Nothing else: paraphrases are rejected.
    """
    q = _squash(quote).strip("\"'“”‘’ ")
    q = q.rstrip(".") if len(q) > 1 else q
    if len(q) < 3:
        return None
    needle = _fold(q)
    for page, text in pages:
        hay = _fold(text)
        at = hay.find(needle)
        if at != -1:
            return VerifiedQuote(text=text[at : at + len(needle)], page=page, start=at)
    return None


def appears_in(term: str, pages: list[tuple[int, str]]) -> bool:
    needle = _fold(_squash(term))
    return bool(needle) and any(needle in _fold(text) for _, text in pages)
