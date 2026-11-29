"""Local tests: no network, no secrets. Run: pip install pytest && pytest -q"""
import os, sys, types
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ["RATE_LIMIT_PER_MIN"] = "5"
os.environ["PREDICT_URL"] = "http://fake-model.invalid"
os.environ["MAX_UPLOAD_MB"] = "1"
import httpx
from fastapi.testclient import TestClient
import app as backend

c = TestClient(backend.app)


class Doc:
    def __init__(self, text, md): self.page_content, self.metadata = text, md


class FakeRetriever:
    def invoke(self, q):
        return [Doc("a", {"uid": "1", "title": "Guide", "url": "https://x.org/g"}),
                Doc("b", {"uid": "2", "title": "Guide dup", "url": "https://x.org/g"}),
                Doc("c", {"uid": "3", "url": "javascript:alert(1)"}),
                Doc("d", {"uid": "4"})]


class FakeLLM:
    class chat:
        class completions:
            @staticmethod
            def create(**k):
                m = types.SimpleNamespace(content="Answer **bold**")
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=m)])


def setup_function(_):
    backend._hits.clear()
    backend.llm_client = FakeLLM
    backend.retriever = FakeRetriever()


def test_sources_shape_and_dedupe():
    r = c.post("/chat", json={"message": "hi"}).json()
    s = r["sources"]
    assert r["answer"] == "Answer bold"
    assert [x["url"] for x in s] == ["https://x.org/g", None, None]  # dup dropped, unsafe url dropped
    assert s[0]["title"] == "Guide" and s[0]["uid"] == "1" and "snippet" in s[0]


def test_no_retriever_gives_empty_sources():
    backend.retriever = None
    assert c.post("/chat", json={"message": "hi"}).json()["sources"] == []


def test_rate_limit():
    codes = [c.post("/chat", json={"message": "hi"}).status_code for _ in range(7)]
    assert codes[:5] == [200] * 5 and codes[5] == 429


def test_api_key_optional():
    backend.APP_API_KEY = "k"
    assert c.post("/chat", json={"message": "hi"}).status_code == 401
    assert c.post("/chat", json={"message": "hi"}, headers={"x-api-key": "k"}).status_code == 200
    backend.APP_API_KEY = ""


def test_groq_errors_mapped():
    class RateLimitError(Exception): pass
    class Boom:
        class chat:
            class completions:
                @staticmethod
                def create(**k): raise RateLimitError("x")
    backend.llm_client = Boom
    assert c.post("/chat", json={"message": "hi"}).status_code == 429


def test_history_capped():
    for i in range(60):
        backend.chat_history_store.append({"m": i})
    assert len(backend.chat_history_store) == 50


def _post_predict(monkeypatch, status, body=b"<html>ngrok</html>", size=100):
    class R:
        status_code = status; text = body.decode(); 
        def json(self): return {"prediction": "NORMAL"}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: R())
    return c.post("/predict", files={"file": ("a.png", b"x" * size, "image/png")})


def test_predict_ok(monkeypatch):
    assert _post_predict(monkeypatch, 200).json() == {"prediction": "NORMAL"}


def test_predict_dead_tunnel_is_clean_503(monkeypatch):
    r = _post_predict(monkeypatch, 404)
    assert r.status_code == 503 and "html" not in r.text.lower()


def test_predict_bad_image_passthrough(monkeypatch):
    assert _post_predict(monkeypatch, 400).status_code == 400


def test_predict_too_big(monkeypatch):
    assert _post_predict(monkeypatch, 200, size=2 * 1024 * 1024).status_code == 413


def test_predict_unreachable(monkeypatch):
    def boom(*a, **k): raise httpx.ConnectError("down")
    monkeypatch.setattr(httpx, "post", boom)
    r = c.post("/predict", files={"file": ("a.png", b"x", "image/png")})
    assert r.status_code == 502
