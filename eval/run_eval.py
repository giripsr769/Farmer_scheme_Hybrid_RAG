"""Compare vector-only, BM25-only and hybrid retrieval:  python -m eval.run_eval

Hit@5 (scheme): an expected scheme URL appears in the top-5 chunks.
Hit@5 (fact)  : the expected amount/fact text appears in the top-5 chunks.
Also reports how the relevance gate treats answerable vs out-of-scope questions.
"""
import argparse
import json
import logging
from pathlib import Path

from app.config import settings
from app.models import get_llm
from app.retriever import SchemeRetriever, extract_filters
from app.taxonomy import Facets

QUESTIONS = Path(__file__).parent / "questions.json"
# (label, mode, use state filter, use sector/beneficiary facet filter)
MODES = [("vector", "vector", True, False), ("bm25", "bm25", True, False), ("hybrid", "hybrid", True, False),
         ("hybrid (no state filter)", "hybrid", False, False),
         ("hybrid + facet filter (hard)", "hybrid", True, True),
         ("hybrid + synonym keywords", "hybrid", True, False)]


def squash(s: str) -> str:
    return "".join(s.lower().split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--verbose", action="store_true", help="list the misses")
    args = ap.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)

    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    oos = [q for q in qs if q.get("out_of_scope")]
    answerable_all = [q for q in qs if not q.get("out_of_scope")]
    retriever = SchemeRetriever(get_llm())
    filters = {q["question"]: extract_filters(q["question"], retriever.known_states, retriever.llm)
               for q in qs}

    print(f"{len(answerable_all)} answerable + {len(oos)} out-of-scope questions, k={args.k}\n")
    for tier in (None, "easy", "hard", "facet"):
        answerable = [q for q in answerable_all if tier is None or q["tier"] == tier]
        n = len(answerable)
        print(f"== {'ALL' if tier is None else tier.upper()} ({n} questions)")
        print(f"{'retriever':<26}{'scheme hit@'+str(args.k):>16}{'fact hit@'+str(args.k):>16}")
        for label, mode, use_filter, use_facets in MODES:
            scheme_hits = fact_hits = facts_n = 0
            for q in answerable:
                state = filters[q["question"]].state if use_filter else None
                f = filters[q["question"]]
                facets = Facets(f.sector, f.beneficiary) if use_facets else None
                query = (retriever.expanded(q["question"], f) if label.endswith("synonym keywords") else q["question"])
                top = retriever.search(query, mode, state, facets)[: args.k]
                hit_s = any(d.metadata["url"] in q["expected_urls"] for d in top)
                scheme_hits += hit_s
                if q["expected_fact"]:
                    facts_n += 1
                    fact_hits += any(squash(q["expected_fact"]) in squash(d.page_content) for d in top)
                if args.verbose and tier is None and not hit_s:
                    print(f"   [{label}] MISS: {q['question']}")
            print(f"{label:<26}{scheme_hits / n:>9.0%} ({scheme_hits}/{n}){fact_hits / facts_n:>8.0%} ({fact_hits}/{facts_n})")
        print()
    answerable = answerable_all

    print("\nRelevance gate (full pipeline, reranker=%s):" % settings.reranker)
    ok = sum(retriever.retrieve(q["question"], filters[q["question"]]).matched for q in answerable)
    rejected = sum(not retriever.retrieve(q["question"], filters[q["question"]]).matched for q in oos)
    print(f"  answerable questions passing the gate : {ok}/{len(answerable)}")
    print(f"  out-of-scope questions rejected       : {rejected}/{len(oos)}")
    if args.verbose:
        for grp, items in (("answerable", answerable), ("out-of-scope", oos)):
            scores = sorted(round(retriever.retrieve(q["question"], filters[q["question"]]).top_score, 2)
                            for q in items)
            print(f"  top scores ({grp}): {scores}")


if __name__ == "__main__":
    main()
