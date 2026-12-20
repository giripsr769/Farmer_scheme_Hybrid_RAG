from fastapi.testclient import TestClient

from app.main import app
from app.schemas import ChatResponse, SourceRef


class StubChat:
    def ask(self, question, session_id=None):
        return ChatResponse(answer=f"echo: {question}", session_id=session_id or "s1",
                            sources=[SourceRef(scheme="X", state="Goa", url="https://u", section="benefits")])


def client():
    app.router.lifespan_context = _noop        # skip building the real index/LLM
    c = TestClient(app)
    app.state.chat = StubChat()
    return c


from contextlib import asynccontextmanager  # noqa: E402


@asynccontextmanager
async def _noop(_app):
    yield


def test_health():
    assert client().get("/health").json() == {"status": "ok"}


def test_chat_returns_structured_result():
    r = client().post("/chat", json={"question": "hi", "session_id": "abc"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "echo: hi" and body["session_id"] == "abc"
    assert body["sources"][0] == {"scheme": "X", "state": "Goa", "url": "https://u", "section": "benefits"}


def test_chat_validates_input():
    assert client().post("/chat", json={"question": ""}).status_code == 422


def test_cors_allows_angular_origin():
    r = client().options("/chat", headers={"Origin": "http://localhost:4200",
                                           "Access-Control-Request-Method": "POST"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:4200"


def test_strip_markers_removes_leaked_scheme_numbers():
    from app.chain import strip_markers
    assert strip_markers("60% subsidy, limited to ₹12,000 (Scheme [1]).") == "60% subsidy, limited to ₹12,000."
    assert strip_markers("Applies to both [1] and [2] schemes") == "Applies to both and schemes"
    assert strip_markers("Subsidy of ₹10,000 (Schemes [1], [2])") == "Subsidy of ₹10,000"


def test_small_talk_detection():
    from app.chain import WELCOME, small_talk_reply
    for t in ["hi", "Hello!", "hey there", "Good morning", "namaste", "what can you do?", "Who are you"]:
        assert small_talk_reply(t) == WELCOME, t
    assert "welcome" in small_talk_reply("Thank you!").lower()
    assert "goodbye" in small_talk_reply("bye").lower()


def test_real_questions_are_not_small_talk():
    from app.chain import small_talk_reply
    for t in ["hi, what is the subsidy for fish vendors in Goa?", "Tamil Nadu schemes?",
              "thanks, but what about documents?", "help me find a dairy scheme"]:
        assert small_talk_reply(t) is None, t


def test_rate_limit_returns_429_with_retry_after(monkeypatch):
    import app.main as main
    from app.ratelimit import RateLimiter
    monkeypatch.setattr(main, "limiter", RateLimiter(2, 60))
    c = client()
    assert [c.post("/chat", json={"question": "hi"}).status_code for _ in range(2)] == [200, 200]
    r = c.post("/chat", json={"question": "hi"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    assert c.get("/health").status_code == 200          # health is never limited


def test_session_id_must_be_safe():
    assert client().post("/chat", json={"question": "hi", "session_id": "bad id!"}).status_code == 422
    assert client().post("/chat", json={"question": "hi", "session_id": "x" * 65}).status_code == 422
