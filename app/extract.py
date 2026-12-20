"""OPTIONAL pipeline step 0.5:  python -m app.extract   then   python -m app.ingest

Uses the LLM to tag each scheme with structured facts (sector, beneficiaries, type, max amount, subsidy %),
then VERIFIES the numeric ones against the scheme's own text - an amount/percentage that does not literally
appear in the text is discarded. Results are cached in data/scheme_facts.json (resumable, re-runs only
changed schemes).
"""
import argparse
import hashlib
import json
import logging
import re
from collections import Counter
from decimal import Decimal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .config import settings
from .ingest import SECTIONS, load_facts, load_schemes
from .models import get_llm
from .taxonomy import BENEFICIARY_HELP, SECTOR_HELP, TAXONOMY_VERSION, Beneficiary, SchemeType, Sector
from .text_utils import clean_text

log = logging.getLogger("extract")

PROMPT = f"""You tag Indian government agriculture/fisheries schemes with structured facts.
Use ONLY the scheme text provided. Do not guess.

sectors (1-3 main ones): {SECTOR_HELP}
beneficiaries: only groups the text names as eligible OR as receiving a special/higher benefit
  (e.g. "For SC/ST/Woman Category" -> sc, st, women). Use general_farmers when any farmer may apply.
  Groups: {BENEFICIARY_HELP}. Leave empty if none is stated.
scheme_type: the main form of help: subsidy, loan, grant, training, insurance, pension, free_supply, other.
max_amount_inr: the LARGEST single rupee ceiling per beneficiary or unit stated for the assistance
  (subsidy cap, loan limit or grant), as a whole number of rupees (1 lakh = 100000, 1 crore = 10000000).
  null if only percentages are given or no amount is stated.
subsidy_percent: the highest subsidy/grant percentage stated, e.g. 75. null if none stated."""


class SchemeFacts(BaseModel):
    sectors: list[Sector] = Field(max_length=3)
    beneficiaries: list[Beneficiary]
    scheme_type: SchemeType
    max_amount_inr: int | None = None
    subsidy_percent: float | None = None


# ------------------------------------------------------------------ grounding check
from .guardrails import _PERCENT as _PCT  # noqa: E402  (50%, 50 percent, 50 per cent)

_MONEY = re.compile(r"(₹|\brs\.?|\binr)?[\s,]*(\d+(?:,\s?\d+)*(?:\.\d+)?)(?:\s*(lakhs?|crores?))?", re.I)
_MULT = {"": 1, "lakh": 100_000, "crore": 10_000_000}


def inr_values(text: str) -> set[int]:
    """Every rupee amount literally present in the text (handles 7, 50,000 / ₹5 lakh / Rs. 12.00 crore)."""
    out = set()
    for m in _MONEY.finditer(text):
        if not (m.group(1) or m.group(3)):                      # bare number: not money
            continue
        unit = (m.group(3) or "").lower().rstrip("s")
        out.add(int(Decimal(m.group(2).replace(",", "").replace(" ", "")) * _MULT[unit]))
    return out


def percent_values(text: str) -> set[Decimal]:
    return {Decimal(m.group(1)).normalize() for m in _PCT.finditer(text)}


def verify(facts: SchemeFacts, full_text: str) -> tuple[dict, list[str]]:
    """Drop numeric facts that are not literally in the text. Returns (facts dict, rejected notes)."""
    d, rejected = facts.model_dump(), []
    if facts.max_amount_inr is not None and facts.max_amount_inr not in inr_values(full_text):
        rejected.append(f"max_amount_inr={facts.max_amount_inr}")
        d["max_amount_inr"] = None
    if facts.subsidy_percent is not None and Decimal(str(facts.subsidy_percent)).normalize() not in percent_values(full_text):
        rejected.append(f"subsidy_percent={facts.subsidy_percent}")
        d["subsidy_percent"] = None
    return d, rejected


# ------------------------------------------------------------------ runner
def scheme_text(s, limit: int | None = None) -> str:
    parts = [f"## {sec}\n{clean_text(getattr(s, sec))}" for sec in SECTIONS if clean_text(getattr(s, sec))]
    text = "\n\n".join(parts)
    return text[:limit] if limit else text


def input_hash(s) -> str:
    return hashlib.sha1(f"{TAXONOMY_VERSION}|{settings.llm_model}|{scheme_text(s)}".encode()).hexdigest()[:16]


def run_extraction(limit: int = 0, force: bool = False) -> dict:
    schemes = [s for s in load_schemes(settings.data_path) if scheme_text(s)]
    path = settings.facts_path
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"items": {}}
    items = store["items"]
    todo = [s for s in schemes if force or items.get(s.url, {}).get("hash") != input_hash(s)]
    cached = len(schemes) - len(todo)
    if limit:
        todo = todo[:limit]
    log.info("%d schemes: %d up to date, extracting %d", len(schemes), cached, len(todo))

    chain = get_llm().with_structured_output(SchemeFacts)
    prompts = [[SystemMessage(PROMPT), HumanMessage(
        f"Scheme: {s.name}\nState: {s.state or 'Not specified'}\n\n{scheme_text(s, 9000)}")] for s in todo]
    results = chain.batch(prompts, config={"max_concurrency": 8}, return_exceptions=True)

    failed = rejected_n = 0
    for s, res in zip(todo, results):
        if isinstance(res, Exception) or res is None:
            failed += 1
            log.warning("Extraction failed for %s: %s", s.url, res)
            continue
        facts, rejected = verify(res, scheme_text(s))
        rejected_n += bool(rejected)
        items[s.url] = {"hash": input_hash(s), "name": s.name, "facts": facts, "rejected": rejected,
                        "raw": res.model_dump()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"extracted": len(todo) - failed, "failed": failed, "with_rejected_numbers": rejected_n,
            "total_cached": len(items)}


def summarize() -> None:
    items = json.loads(settings.facts_path.read_text(encoding="utf-8"))["items"].values()
    facts = [v["facts"] for v in items]
    print("\nsectors      :", dict(Counter(s for f in facts for s in f["sectors"]).most_common()))
    print("beneficiaries:", dict(Counter(b for f in facts for b in f["beneficiaries"]).most_common()))
    print("scheme_type  :", dict(Counter(f["scheme_type"] for f in facts).most_common()))
    print(f"max_amount_inr found for {sum(f['max_amount_inr'] is not None for f in facts)}/{len(facts)}, "
          f"subsidy_percent for {sum(f['subsidy_percent'] is not None for f in facts)}/{len(facts)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="re-extract everything")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    print(run_extraction(args.limit, args.force))
    summarize()
