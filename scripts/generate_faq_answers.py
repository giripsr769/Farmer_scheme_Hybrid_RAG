"""OPTIONAL: turn the question-only `faqs` field into Q&A pairs grounded in each scheme's own text.

    python -m scripts.generate_faq_answers            # writes data/faq_answers.json (resumable)
    python -m scripts.generate_faq_answers --limit 5  # try a few first
    python -m app.ingest                              # re-index: picks the file up as section 'faq'

Answers come only from the scheme text; questions it cannot answer are dropped, never guessed.
"""
import argparse
import json
import logging
import re
from pathlib import Path

from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.ingest import SECTIONS, load_schemes
from app.models import get_llm
from app.text_utils import clean_text

PROMPT = """You are given the official text of an Indian government scheme and a list of FAQ questions.
Answer each question using ONLY the scheme text. Quote amounts, percentages and steps exactly.
If the text does not answer a question, leave `answer` empty. Never guess."""


class QA(BaseModel):
    question: str
    answer: str


class QAList(BaseModel):
    items: list[QA]


def questions_of(faqs: str) -> list[str]:
    return [q.strip() for q in re.split(r"\n\s*\n", clean_text(faqs)) if q.strip().endswith("?")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N schemes")
    ap.add_argument("--out", type=Path, default=settings.faq_answers_path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    done = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    llm = get_llm().with_structured_output(QAList)
    todo = [s for s in load_schemes(settings.data_path) if s.url not in done and questions_of(s.faqs)]
    for n, s in enumerate(todo[: args.limit or None], 1):
        text = "\n\n".join(f"## {sec}\n{clean_text(getattr(s, sec))}" for sec in SECTIONS if getattr(s, sec))
        qs = questions_of(s.faqs)
        out = llm.invoke([SystemMessage(PROMPT), HumanMessage(
            f"Scheme: {s.name} ({s.state})\n\n{text}\n\nQuestions:\n" + "\n".join(f"- {q}" for q in qs))])
        done[s.url] = [{"question": i.question, "answer": i.answer} for i in out.items if i.answer.strip()]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        logging.info("[%d/%d] %s: kept %d/%d", n, len(todo), s.name[:60], len(done[s.url]), len(qs))


if __name__ == "__main__":
    main()
