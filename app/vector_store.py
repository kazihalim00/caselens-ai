"""ChromaDB-backed store of document chunks, partitioned by case number."""

from dataclasses import dataclass

from chromadb.api.models.Collection import Collection

from .grounding import BM25, reciprocal_rank_fusion


@dataclass
class Excerpt:
    text: str
    filename: str
    page: int
    distance: float | None
    start: int = 0


def _doc_filter(case_number: int, filename: str) -> dict:
    return {"$and": [{"case_number": case_number}, {"filename": filename}]}


class CaseStore:
    def __init__(self, collection: Collection):
        self.collection = collection

    def index_document(
        self, case_number: int, filename: str, pages: list[list[tuple[int, str]]]
    ) -> int:
        """Store chunks for one file. `pages[i]` holds (start_offset, chunk) pairs of page i+1.

        Re-uploading the same file for the same case replaces its old chunks,
        so a shorter new version never leaves stale chunks behind.
        The offset is saved so the full page text can be rebuilt later.
        """
        self.delete_document(case_number, filename)

        ids, documents, metadatas = [], [], []
        for page_num, chunks in enumerate(pages, start=1):
            for chunk_num, (offset, chunk) in enumerate(chunks):
                ids.append(f"case_{case_number}_{filename}_{len(ids)}")
                documents.append(chunk)
                metadatas.append(
                    {
                        "case_number": case_number,
                        "filename": filename,
                        "page": page_num,
                        "chunk": chunk_num,
                        "start": offset,
                    }
                )

        if ids:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(ids)

    def delete_document(self, case_number: int, filename: str) -> int:
        """Remove every chunk of one file in one case. Returns how many were removed."""
        found = self.collection.get(where=_doc_filter(case_number, filename), include=[])
        if found["ids"]:
            self.collection.delete(ids=found["ids"])
        return len(found["ids"])

    def get_document_pages(self, case_number: int, filename: str) -> list[tuple[int, str]]:
        """Rebuild the text of each page from its stored chunks.

        Chunks overlap, so every chunk after the first on a page starts with
        text we already have. Each chunk's start offset tells us how much of it
        is new.
        """
        found = self.collection.get(
            where=_doc_filter(case_number, filename), include=["documents", "metadatas"]
        )
        rows = zip(found["documents"] or [], found["metadatas"] or [], strict=True)
        return sorted(_rebuild(rows).items())

    def _where(self, case_number: int, filename: str | None) -> dict:
        return _doc_filter(case_number, filename) if filename else {"case_number": case_number}

    def search(
        self, case_number: int, question: str, top_k: int, filename: str | None = None
    ) -> list[Excerpt]:
        """Hybrid retrieval: vector search and BM25 keyword search, merged with RRF.

        Vectors find chunks that mean the same thing in other words; BM25 finds
        exact clause numbers, names, amounts and dates that embeddings blur.
        """
        where = self._where(case_number, filename)
        found = self.collection.get(where=where, include=["documents", "metadatas"])
        ids = found["ids"] or []
        if not ids:
            return []
        rows = {
            i: (d, m) for i, d, m in zip(ids, found["documents"], found["metadatas"], strict=True)
        }

        pool = min(len(ids), max(top_k * 3, top_k))
        results = self.collection.query(query_texts=[question], n_results=pool, where=where)
        vector_ids = results["ids"][0] if results["ids"] else []
        dists = results["distances"][0] if results.get("distances") else [None] * len(vector_ids)
        distance = dict(zip(vector_ids, dists, strict=True))

        bm25 = BM25([rows[i][0] for i in ids]).scores(question)
        keyword_ids = [i for s, i in sorted(zip(bm25, ids, strict=True), key=lambda p: -p[0]) if s]

        merged = reciprocal_rank_fusion([vector_ids, keyword_ids[:pool]])[:top_k]
        out = []
        for i in merged:
            text, meta = rows[i]
            out.append(
                Excerpt(
                    text=text,
                    filename=meta["filename"],
                    page=int(meta["page"]),
                    distance=distance.get(i),
                    start=int(meta.get("start", 0)),
                )
            )
        return out

    def get_page(self, case_number: int, filename: str, page: int) -> str | None:
        """Full text of one page, rebuilt from its chunks."""
        found = self.collection.get(
            where={"$and": [{"case_number": case_number}, {"filename": filename}, {"page": page}]},
            include=["documents", "metadatas"],
        )
        if not found["ids"]:
            return None
        return _rebuild(zip(found["documents"], found["metadatas"], strict=True)).get(page)

    def list_documents(self, case_number: int | None = None) -> list[dict]:
        where = {"case_number": case_number} if case_number is not None else None
        metas = self.collection.get(where=where, include=["metadatas"])["metadatas"] or []
        summary: dict[tuple[int, str], dict] = {}
        for m in metas:
            key = (int(m["case_number"]), m["filename"])
            entry = summary.setdefault(
                key,
                {"case_number": key[0], "filename": key[1], "chunks": 0, "pages": 0},
            )
            entry["chunks"] += 1
            entry["pages"] = max(entry["pages"], int(m["page"]))
        return sorted(summary.values(), key=lambda e: (e["case_number"], e["filename"]))


def _rebuild(rows) -> dict[int, str]:
    """Join overlapping chunks back into page texts.

    Chunks overlap, so every chunk after the first on a page starts with text we
    already have. Each chunk's start offset tells us how much of it is new.
    """
    ordered = sorted(rows, key=lambda r: (int(r[1]["page"]), int(r[1].get("chunk", 0))))
    pages: dict[int, str] = {}
    for text, meta in ordered:
        page, start = int(meta["page"]), int(meta.get("start", 0))
        have = pages.get(page, "")
        if start <= len(have):
            pages[page] = have + text[len(have) - start :]
        else:  # a gap should not happen, but never glue words together
            pages[page] = f"{have} {text}"
    return pages
