"""Chat UI:  streamlit run ui/streamlit_app.py   (talks to the RAG chain directly, no API server needed)"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from app import store  # noqa: E402
from app.chain import WELCOME, SchemeChat  # noqa: E402
from app.models import get_llm  # noqa: E402
from app.retriever import SchemeRetriever  # noqa: E402

st.set_page_config(page_title="Government Scheme Finder", page_icon="🌾", layout="centered")

SAMPLES = [
    "What is the subsidy for women fish vendors in Goa?",
    "Support for farmers who cultivate makhana in Bihar",
    "Loan for a person with disability to start farming",
    "Subsidy for vermicompost units in Uttarakhand",
]


@st.cache_resource(show_spinner="Loading scheme index...")
def load_chat() -> SchemeChat:
    llm = get_llm()
    return SchemeChat(SchemeRetriever(llm), llm)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    by_scheme: dict[str, dict] = {}
    for s in sources:
        e = by_scheme.setdefault(s["url"], {**s, "sections": []})
        e["sections"].append(s["section"])
    with st.expander(f"Sources ({len(by_scheme)})"):
        for s in by_scheme.values():
            st.markdown(f"**[{s['scheme']}]({s['url']})**  \n"
                        f"{s['state'] or 'Central / not specified'} · sections: {', '.join(s['sections'])}")


def ask(question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching schemes..."):
            try:
                res = chat.ask(question, st.session_state.session_id)
                msg = {"role": "assistant", "content": res.answer,
                       "sources": [s.model_dump() for s in res.sources]}
            except Exception as e:  # noqa: BLE001
                msg = {"role": "assistant", "content": f"Sorry, something went wrong: {e}", "sources": []}
        st.markdown(msg["content"])
        render_sources(msg["sources"])
    st.session_state.messages.append(msg)


# ---------------------------------------------------------------- page
st.title("🌾 Government Scheme Finder")
st.caption("Ask about Indian agriculture & fisheries schemes. Answers come only from the scheme data.")

if not store.index_exists():
    st.error("No index found. Run `python -m app.ingest` first, then reload this page.")
    st.stop()

chat = load_chat()


def new_conversation() -> None:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME, "sources": []}]
    st.session_state.session_id = uuid.uuid4().hex


if "messages" not in st.session_state:
    new_conversation()

with st.sidebar:
    st.header("Try asking")
    for i, q in enumerate(SAMPLES):
        if st.button(q, key=f"sample{i}", use_container_width=True):
            st.session_state.pending = q
    st.divider()
    if st.button("🗑️ New conversation", use_container_width=True):
        new_conversation()
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        render_sources(m.get("sources", []))

question = st.chat_input("Ask about a scheme...") or st.session_state.pop("pending", None)
if question:
    ask(question)
