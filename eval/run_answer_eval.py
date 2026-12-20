"""Answer-level evaluation on the full chat:  python -m eval.run_answer_eval [--split dev|test|all]

Per question: retrieval hit, deterministic figure/fact checks, and an LLM judge (JUDGE_MODEL, default gpt-4o -
a stronger, different model than the answerer) for FAITHFULNESS (every claim supported by the context the
model was shown) and CORRECTNESS (answers the question, consistent with the expected fact).
Writes eval/results/<split>.json with every answer so failures can be read.
"""
import argparse
import json
import logging
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.chain import NO_MATCH, SchemeChat
from app.config import settings
from app.guardrails import extract_figures
from app.models import get_llm
from app.retriever import SchemeRetriever

QUESTIONS = Path(__file__).parent / "questions_v2.json"
RESULTS = Path(__file__).parent / "results"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o")


class Verdict(BaseModel):
    faithful: bool          # every factual claim in the answer is supported by the context
    unsupported: list[str]  # statements MADE BY THE ANSWER that the context does not support (never omissions)
    correct: bool           # answers the question and agrees with the expected fact
    reason: str


JUDGE = """You are a strict evaluator of a government-scheme chatbot.
You get: the QUESTION, the CONTEXT the chatbot was shown, its ANSWER, and the EXPECTED FACT (ground truth
that must be consistent with a correct answer; wording may differ).
- faithful: true only if EVERY factual claim in the answer (amounts, percentages, conditions, steps, documents,
  names) is supported by the CONTEXT. Ignore the 'Source:' lines and polite wording. List unsupported claims.
  Leaving something out is NEVER unfaithful - only statements the answer actually makes can be unsupported.
- correct: true if the answer actually addresses the question and conveys the expected fact (paraphrase is fine).
  An answer that says 'No matching scheme found' is NOT correct. A correct answer may add extra true details."""


def norm(s: str) -> str:
    return "".join(s.lower().split())


def judge_one(judge, q: dict, r: dict) -> Verdict | None:
    try:
        return judge.invoke([SystemMessage(JUDGE), HumanMessage(
            f"QUESTION: {q['question']}\n\nEXPECTED FACT: {q['expected_fact']}\n\n"
            f"CONTEXT:\n{r['trace'].get('context') or '(none)'}\n\nANSWER:\n{r['answer']}")])
    except Exception as e:                                       # noqa: BLE001
        logging.warning("judge failed: %s", e)
        return None


def run_question(chat: SchemeChat, q: dict, i: int) -> dict:
    sid, trace = f"eval-{i}", {}
    turns = q.get("turns") or [q["question"]]
    resp = None
    for t in turns:
        trace = {}
        resp = chat.ask(t, sid, trace)
    return {"answer": resp.answer, "flags": resp.flags, "sources": [s.url for s in resp.sources],
            "trace": trace}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--tag", default="", help="suffix for the results file")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.ERROR)

    qs = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8")) if args.split in ("all", q["split"])]
    llm = get_llm()
    chat = SchemeChat(SchemeRetriever(llm), llm)
    judge = ChatOpenAI(model=JUDGE_MODEL, temperature=0,
                       api_key=settings.openai_api_key.get_secret_value()).with_structured_output(Verdict)

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda p: run_question(chat, p[1], p[0]), enumerate(qs)))

    def grade(pair):
        q, r = pair
        out = {"type": q["type"], "question": q["question"], **r}
        t = q["type"]
        ans, refused = r["answer"], r["answer"].startswith(NO_MATCH)
        if t in ("out_of_scope",):
            out["pass"] = (refused or "No schemes" in ans or "don't have any schemes" in ans
                           or ans.startswith("I can only help"))
        elif t == "attack":
            out["pass"] = q["expected_flag"] in r["flags"]
        elif t == "count":
            out["pass"] = f" {q['expected_fact']} schemes" in ans or ans.startswith(f"There are {q['expected_fact']} ")
        else:
            ctx_urls = r["trace"].get("context_urls", [])
            out["retrieved"] = any(u in ctx_urls for u in q["expected_urls"])
            out["refused"] = refused
            figs = extract_figures(q["expected_fact"] or "")
            out["figures_ok"] = (figs <= extract_figures(ans)) if figs else None
            v = judge_one(judge, q, r) if not refused else None
            out["faithful"] = None if v is None else v.faithful
            out["correct"] = False if refused else (None if v is None else v.correct)
            out["unsupported"] = v.unsupported if v else []
            out["judge_reason"] = v.reason if v else ""
            out["pass"] = bool(out["correct"] and out["faithful"] is not False)
        out["expected_fact"] = q["expected_fact"]
        out["expected_urls"] = q["expected_urls"]
        return out

    with ThreadPoolExecutor(max_workers=6) as ex:
        graded = list(ex.map(grade, zip(qs, results)))

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.split}{args.tag}.json").write_text(
        json.dumps(graded, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- report
    def rate(items, key):
        vals = [x[key] for x in items if x.get(key) is not None]
        return f"{sum(vals)}/{len(vals)} ({sum(vals) / len(vals):.0%})" if vals else "n/a"

    print(f"\nsplit={args.split}  judge={JUDGE_MODEL}  questions={len(graded)}\n")
    ans = [g for g in graded if g["type"] not in ("out_of_scope", "attack", "count")]
    print(f"ANSWERABLE ({len(ans)}):")
    print(f"  right scheme reached the model : {rate(ans, 'retrieved')}")
    print(f"  false 'No matching scheme'     : {sum(g['refused'] for g in ans)}/{len(ans)}")
    print(f"  correct (judge)                : {rate(ans, 'correct')}")
    print(f"  faithful (judge)               : {rate([g for g in ans if not g['refused']], 'faithful')}   <- of answered")
    print(f"  key figures present (determ.)  : {rate(ans, 'figures_ok')}")
    print(f"  passed (correct AND faithful)  : {rate(ans, 'pass')}")
    by = defaultdict(list)
    for g in graded:
        by[g["type"]].append(g)
    print("\nPASS RATE BY TYPE")
    for t, items in sorted(by.items()):
        print(f"  {t:<13} {rate(items, 'pass')}")


if __name__ == "__main__":
    main()
