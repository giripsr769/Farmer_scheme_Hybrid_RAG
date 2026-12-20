"""PIPELINE 1 - Ingestion:  python -m app.ingest

JSON -> validate -> clean -> one chunk per non-empty section (+ context header) -> Chroma + chunks.jsonl.
Idempotent: the collection is rebuilt from scratch with deterministic ids on every run.
"""
import hashlib
import json
import logging
from pathlib import Path

from langchain_core.documents import Document
from pydantic import ValidationError

from . import store
from .config import settings
from .schemas import Scheme
from .taxonomy import facts_to_metadata
from .text_utils import clean_text, split_section

log = logging.getLogger("ingest")

SECTIONS = ["details", "benefits", "eligibility", "exclusions",
            "application_process", "documents_required"]


def scheme_id(url: str) -> str:
    return hashlib.sha1(url.strip().lower().encode("utf-8")).hexdigest()[:12]


def is_central(state: str) -> bool:
    """Ministry-level / unspecified schemes apply to every state."""
    s = state.strip().lower()
    return s == "" or s.startswith("ministry")


def load_schemes(path: Path) -> list[Scheme]:
    """Accepts a JSON array, a single JSON object, or one JSON object per line."""
    text = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = data.get("schemes", [data])
    schemes, seen = [], set()
    for i, raw in enumerate(data):
        try:
            s = Scheme.model_validate(raw)
        except ValidationError as e:
            log.warning("Skipping record %d: %s", i, e.errors()[0]["msg"])
            continue
        if s.url in seen:
            log.warning("Skipping duplicate url %s", s.url)
            continue
        seen.add(s.url)
        schemes.append(s)
    return schemes


def load_faq_answers(path: Path) -> dict[str, list[dict]]:
    """Optional output of scripts/generate_faq_answers.py: {url: [{"question","answer"}]}."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def load_facts(path: Path | None = None) -> dict[str, dict]:
    """url -> verified structured facts (output of `python -m app.extract`); {} if not run yet."""
    path = path or settings.facts_path
    if not path.exists():
        return {}
    return {url: v["facts"] for url, v in json.loads(path.read_text(encoding="utf-8")).get("items", {}).items()}


def build_chunks(schemes: list[Scheme], faq_answers: dict[str, list[dict]] | None = None,
                 max_chars: int | None = None, facts: dict[str, dict] | None = None) -> list[Document]:
    max_chars = max_chars or settings.max_chunk_chars
    faq_answers = faq_answers or {}
    facts = facts or {}
    chunks: list[Document] = []
    for s in schemes:
        name, state = clean_text(s.name), clean_text(s.state)
        sid = scheme_id(s.url)
        fact_md = facts_to_metadata(facts[s.url]) if s.url in facts else {}
        sections = {sec: getattr(s, sec) for sec in SECTIONS}
        if s.url in faq_answers:
            sections["faq"] = "\n\n".join(
                f"Q: {clean_text(q['question'])}\nA: {clean_text(q['answer'])}"
                for q in faq_answers[s.url] if q.get("question") and q.get("answer")
            )
        for section, raw in sections.items():
            parts = split_section(raw, max_chars)          # [] for empty sections
            for i, body in enumerate(parts):
                label = section if len(parts) == 1 else f"{section} (part {i + 1}/{len(parts)})"
                header = f"Scheme: {name} | State: {state or 'Not specified'} | Section: {label}"
                chunks.append(Document(
                    page_content=f"{header}\n{body}",
                    metadata={
                        "scheme": name, "state": state, "section": section,
                        "url": s.url.strip(), "scheme_id": sid, "part": i,
                        "scope": "central" if is_central(state) else "state",
                        "chunk_id": f"{sid}:{section}:{i}",
                        **fact_md,                        # sector_*, ben_*, scheme_type, max_amount_inr, ...
                    },
                ))
    return chunks


def run_ingestion(batch_size: int = 200) -> int:
    schemes = load_schemes(settings.data_path)
    if not schemes:
        raise SystemExit(f"No valid schemes found in {settings.data_path}")
    facts = load_facts()
    if not facts:
        log.warning("No structured facts found (run `python -m app.extract` to enable sector/beneficiary filters)")
    chunks = build_chunks(schemes, load_faq_answers(settings.faq_answers_path), facts=facts)

    vs = store.get_vectorstore()
    vs.delete_collection()                       # idempotent rebuild: no duplicates, no stale chunks
    vs = store.get_vectorstore()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        vs.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])
        log.info("Embedded %d/%d", min(i + batch_size, len(chunks)), len(chunks))
    store.save_chunks(chunks)
    log.info("Indexed %d schemes -> %d chunks", len(schemes), len(chunks))
    return len(chunks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(f"Done. {run_ingestion()} chunks indexed.")
