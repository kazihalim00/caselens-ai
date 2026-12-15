"""Shared fixtures: an in-memory vector store and a fake LLM (no network, no API key)."""

import hashlib
import json
import os
import re
import uuid

import chromadb
import numpy as np
import pymupdf
import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from fastapi.testclient import TestClient

os.environ.setdefault("CHROMA_PATH", os.path.join(os.path.dirname(__file__), ".chroma_test"))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.vector_store import CaseStore  # noqa: E402


class BagOfWordsEmbedding(EmbeddingFunction[Documents]):
    """Deterministic, offline embedding: hashed word counts.

    Good enough for tests: chunks that share words with the question rank higher.
    """

    DIM = 256

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vec = np.zeros(self.DIM, dtype=np.float32)
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
            norm = np.linalg.norm(vec)
            vectors.append(vec / norm if norm else vec)
        return vectors

    @staticmethod
    def name() -> str:
        return "bag-of-words-test"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "BagOfWordsEmbedding":
        return BagOfWordsEmbedding()


class FakeLLM:
    """Records every call and returns canned replies.

    `reply` may be a string, or a function of the user prompt (used to pick
    sentence ids, which depend on retrieval order).
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reply = self.select("monthly rent")

    @staticmethod
    def select(*phrases: str):
        """Reply with the ids of the numbered sentences that contain any phrase."""

        def pick(user: str) -> str:
            ids = [
                m.group(1)
                for m in re.finditer(r"^\[(S\d+)\] .*$", user, re.MULTILINE)
                if any(p.lower() in m.group(0).lower() for p in phrases)
            ]
            return json.dumps({"answerable": bool(ids), "sentence_ids": ids})

        return pick

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        self.calls.append({"system": system, "user": user, "json_mode": json_mode})
        return self.reply(user) if callable(self.reply) else self.reply


def make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def store() -> CaseStore:
    client = chromadb.EphemeralClient()
    collection = client.create_collection(
        name=f"test_{uuid.uuid4().hex}", embedding_function=BagOfWordsEmbedding()
    )
    return CaseStore(collection)


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(store: CaseStore, llm: FakeLLM) -> TestClient:
    settings = Settings(groq_api_key="test-key", chunk_size=200, chunk_overlap=40)
    return TestClient(create_app(settings=settings, store=store, llm=llm))


@pytest.fixture
def lease_pdf() -> bytes:
    return make_pdf(
        [
            "Lease Agreement between Alpha Holdings Ltd and Rahim Uddin. "
            "The monthly rent is 500 USD, payable on the first day of each month.",
            "The tenant must give 60 days written notice before termination. "
            "The agreement ends on 31 December 2027.",
        ]
    )


def upload(client: TestClient, pdf: bytes, case_number: int = 101, name: str = "lease.pdf"):
    return client.post(
        f"/upload-document?case_number={case_number}",
        files={"file": (name, pdf, "application/pdf")},
    )


def as_json(data: dict) -> str:
    return json.dumps(data)
