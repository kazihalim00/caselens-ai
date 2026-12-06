"""ChromaDB-backed store of document chunks, partitioned by case number."""

from dataclasses import dataclass

from chromadb.api.models.Collection import Collection


@dataclass
class Excerpt:
    text: str
    filename: str
    page: int
    distance: float | None


class CaseStore:
    def __init__(self, collection: Collection):
        self.collection = collection

    def index_document(self, case_number: int, filename: str, pages: list[list[str]]) -> int:
        """Store chunks for one file. `pages[i]` holds the chunks of page i+1.

        Re-uploading the same file for the same case replaces its old chunks,
        so a shorter new version never leaves stale chunks behind.
        """
        self.collection.delete(
            where={"$and": [{"case_number": case_number}, {"filename": filename}]}
        )

        ids, documents, metadatas = [], [], []
        for page_num, chunks in enumerate(pages, start=1):
            for chunk in chunks:
                ids.append(f"case_{case_number}_{filename}_{len(ids)}")
                documents.append(chunk)
                metadatas.append(
                    {"case_number": case_number, "filename": filename, "page": page_num}
                )

        if ids:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(ids)

    def search(self, case_number: int, question: str, top_k: int) -> list[Excerpt]:
        results = self.collection.query(
            query_texts=[question],
            n_results=top_k,
            where={"case_number": case_number},
        )
        docs = results["documents"][0] if results["documents"] else []
        metas = results["metadatas"][0] if results["metadatas"] else []
        dists = results["distances"][0] if results.get("distances") else [None] * len(docs)
        return [
            Excerpt(text=d, filename=m["filename"], page=int(m["page"]), distance=dist)
            for d, m, dist in zip(docs, metas, dists, strict=True)
        ]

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
