from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.security import RateLimiter


def make(store, llm, **kw):
    return TestClient(create_app(Settings(groq_api_key="k", **kw), store=store, llm=llm))


def test_api_requires_token_when_configured(store, llm):
    client = make(store, llm, access_tokens=("secret-1",))
    assert client.get("/health").status_code == 200  # public
    assert client.get("/").status_code == 200  # app shell is public, data is not
    assert client.get("/documents").status_code == 401
    bad = {"Authorization": "Bearer nope"}
    assert client.get("/documents", headers=bad).status_code == 401
    ok = {"Authorization": "Bearer secret-1"}
    assert client.get("/documents", headers=ok).status_code == 200


def test_rate_limit_returns_429(store, llm):
    client = make(store, llm, rate_limit_per_minute=2)
    codes = [client.post("/sample?case_number=1").status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_rate_limiter_window():
    limiter = RateLimiter(1)
    assert limiter.allow("x", now=0)
    assert not limiter.allow("x", now=30)
    assert limiter.allow("x", now=61)


def test_security_headers_and_request_id(store, llm):
    res = make(store, llm).get("/health", headers={"X-Request-ID": "abc"})
    assert res.headers["X-Request-ID"] == "abc"
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.json()["answer_mode"] == "llm"
