from decimal import Decimal

from app.extract import SchemeFacts, inr_values, percent_values, verify
from app.ingest import build_chunks
from app.retriever import QueryFilters, SchemeRetriever, extract_filters
from app.schemas import Scheme
from app.taxonomy import Facets, facts_to_metadata

TEXT = ("Grant up to ₹ 7, 50,000/-. Rs. 12.00 crore per lab. Assistance of ₹1.00 lakh per hectare. "
        "A subsidy of ₹,1000/- per quintal. 50 per cent grant, 85 percent loan, 60% subsidy. 4 hectares, 30 Kg.")


# ----------------------------------------------------------------- grounding check
def test_inr_values_handle_data_formats():
    v = inr_values(TEXT)
    assert {750000, 120_000_000, 100_000, 1000} <= v
    assert 4 not in v and 30 not in v                       # bare numbers are not money


def test_percent_values_accept_all_spellings():
    assert percent_values(TEXT) == {Decimal(50), Decimal(85), Decimal(60)}


def test_verify_drops_numbers_not_in_text():
    facts = SchemeFacts(sectors=["fisheries"], beneficiaries=["women"], scheme_type="subsidy",
                        max_amount_inr=999999, subsidy_percent=60)
    d, rejected = verify(facts, TEXT)
    assert d["max_amount_inr"] is None and d["subsidy_percent"] == 60
    assert rejected == ["max_amount_inr=999999"]


def test_verify_keeps_grounded_numbers():
    facts = SchemeFacts(sectors=["crops"], beneficiaries=[], scheme_type="grant",
                        max_amount_inr=750000, subsidy_percent=50)
    assert verify(facts, TEXT) == (facts.model_dump(), [])


# ----------------------------------------------------------------- metadata + facets
FACTS = {"sectors": ["fisheries", "horticulture"], "beneficiaries": ["sc", "women"],
         "scheme_type": "subsidy", "max_amount_inr": 12000, "subsidy_percent": 60.0}


def test_facts_flatten_to_chroma_safe_metadata():
    md = facts_to_metadata(FACTS)
    assert md["sector_fisheries"] is True and md["ben_sc"] is True and md["max_amount_inr"] == 12000
    assert all(isinstance(v, (bool, int, float, str)) for v in md.values())
    assert "max_amount_inr" not in facts_to_metadata({**FACTS, "max_amount_inr": None})   # None not allowed


def test_facets_match_and_clauses():
    md = facts_to_metadata(FACTS)
    assert Facets("fisheries", "sc").matches(md) and not Facets("crops").matches(md)
    assert Facets(min_amount_inr=10000).matches(md) and not Facets(min_amount_inr=50000).matches(md)
    assert not Facets(min_amount_inr=1).matches({"has_facts": True})        # no amount stated -> excluded
    assert Facets("fisheries", None, 5000).clauses() == [
        {"sector_fisheries": True}, {"max_amount_inr": {"$gte": 5000}}]
    assert not Facets().any()


def test_chunks_carry_facts_only_when_available():
    s = Scheme(name="A", url="https://u/a", state="Goa", details="d", benefits="b")
    with_facts = build_chunks([s], facts={"https://u/a": FACTS})
    without = build_chunks([s])
    assert all(c.metadata["sector_fisheries"] and c.metadata["has_facts"] for c in with_facts)
    assert all("has_facts" not in c.metadata for c in without)


# ----------------------------------------------------------------- question analysis
class FakeLLM:
    def __init__(self, **kw):
        self.out = QueryFilters(**kw)

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        return self.out


STATES = ["Goa", "Gujarat"]


def test_catch_all_sector_other_is_not_a_filter():
    f = extract_filters("schemes for disabled people", STATES, FakeLLM(sector="other", beneficiary="persons_with_disabilities"))
    assert f.sector is None and f.beneficiary == "persons_with_disabilities"


def test_sector_beneficiary_amount_pass_through_and_zero_amount_ignored():
    f = extract_filters("fisheries schemes for SC in Goa above 5 lakh", STATES,
                        FakeLLM(state="Goa", sector="fisheries", beneficiary="sc", min_amount_inr=500000, intent="list"))
    assert (f.state, f.sector, f.beneficiary, f.min_amount_inr, f.intent) == ("Goa", "fisheries", "sc", 500000, "list")
    assert extract_filters("x", STATES, FakeLLM(min_amount_inr=0)).min_amount_inr is None


# ----------------------------------------------------------------- catalog list/count
def _retriever(has_facts=True):
    r = SchemeRetriever.__new__(SchemeRetriever)
    def entry(name, state, scope, text, **md):
        return {"scheme": name, "state": state, "url": f"https://u/{name}", "scope": scope, "text": text,
                "meta": {"has_facts": True, **md} if has_facts else {}}
    r._catalog = {
        "1": entry("Boat", "Goa", "state", "fish boat", sector_fisheries=True, ben_sc=True, max_amount_inr=60000),
        "2": entry("Net", "Goa", "state", "fish net", sector_fisheries=True, max_amount_inr=5000),
        "3": entry("Cow", "Goa", "state", "dairy cow", sector_dairy_livestock=True),
        "4": entry("Central fish", "Ministry X", "central", "fish scheme", sector_fisheries=True, max_amount_inr=900000),
    }
    r.has_facts = has_facts
    return r


def test_list_schemes_by_sector_uses_facts():
    out = _retriever().list_schemes(QueryFilters(state="Goa", sector="fisheries"))
    assert out["method"] == "facets" and [e["scheme"] for e in out["state_schemes"]] == ["Boat", "Net"]
    assert [e["scheme"] for e in out["central"]] == ["Central fish"]


def test_list_schemes_combined_and_amount_filters():
    r = _retriever()
    assert [e["scheme"] for e in r.list_schemes(QueryFilters(state="Goa", sector="fisheries", beneficiary="sc"))["state_schemes"]] == ["Boat"]
    out = r.list_schemes(QueryFilters(min_amount_inr=50000))
    assert out["total"] == 2 and dict(out["by_state"]) == {"Goa": 1, "Ministry X": 1}


def test_list_schemes_falls_back_to_keywords_without_facts():
    out = _retriever(has_facts=False).list_schemes(QueryFilters(state="Goa", sector="fisheries"))
    assert out["method"] == "keyword" and len(out["state_schemes"]) == 2
