from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.schemas import ChatResponse, SourceRef

UI = str(Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py")


def test_ui_chat_roundtrip(monkeypatch):
    from app import chain, retriever, store

    class StubChat:
        def ask(self, q, sid=None):
            return ChatResponse(answer=f"ans: {q}", session_id=sid or "s", sources=[
                SourceRef(scheme="Fish Aid", state="Goa", url="https://u/1", section="benefits")])

    monkeypatch.setattr(store, "index_exists", lambda: True)
    monkeypatch.setattr(retriever, "SchemeRetriever", lambda llm: None)
    monkeypatch.setattr(chain, "SchemeChat", lambda r, l: StubChat())
    import app.models as models
    monkeypatch.setattr(models, "get_llm", lambda *a, **k: None)

    at = AppTest.from_file(UI, default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("hello").run()
    assert not at.exception
    assert [m.markdown[0].value for m in at.chat_message][-1] == "ans: hello"
