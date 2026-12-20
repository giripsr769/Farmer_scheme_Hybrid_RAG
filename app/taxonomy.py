"""Closed vocabularies for the structured facts. Closed lists keep filters reliable (no free-text drift)."""
from dataclasses import dataclass
from typing import Literal

Sector = Literal[
    "fisheries", "dairy_livestock", "crops", "horticulture", "irrigation_water", "seeds_inputs",
    "farm_mechanization", "storage_processing_marketing", "credit_insurance", "forestry",
    "skills_training", "other",
]
Beneficiary = Literal[
    "sc", "st", "women", "youth", "persons_with_disabilities", "fishermen",
    "small_marginal_farmers", "farmer_groups", "general_farmers",
]
SchemeType = Literal["subsidy", "loan", "grant", "training", "insurance", "pension", "free_supply", "other"]

SECTORS = list(Sector.__args__)
BENEFICIARIES = list(Beneficiary.__args__)
TAXONOMY_VERSION = "1"        # bump to force re-extraction

SECTOR_HELP = ("fisheries (fish, boats, nets, aquaculture); dairy_livestock (cattle, goat, sheep, poultry, "
               "fodder, veterinary); crops (field crops, pulses, oilseeds, cereals); horticulture (fruits, "
               "vegetables, spices, flowers, makhana); irrigation_water; seeds_inputs (seeds, fertiliser, "
               "bio-inputs); farm_mechanization (tractors, machinery); storage_processing_marketing; "
               "credit_insurance (loans, interest subvention, crop insurance); forestry; skills_training; other")
BENEFICIARY_HELP = ("sc / st (Scheduled Caste / Tribe), women, youth, persons_with_disabilities, fishermen, "
                    "small_marginal_farmers, farmer_groups (FPOs, SHGs, cooperatives), general_farmers "
                    "(open to any farmer)")


@dataclass(frozen=True)
class Facets:
    """Structured filters derived from a question. Stored on every chunk as flat metadata."""

    sector: str | None = None
    beneficiary: str | None = None
    min_amount_inr: int | None = None

    def any(self) -> bool:
        return bool(self.sector or self.beneficiary or self.min_amount_inr)

    def clauses(self) -> list[dict]:                           # Chroma `where` fragments
        out = []
        if self.sector:
            out.append({f"sector_{self.sector}": True})
        if self.beneficiary:
            out.append({f"ben_{self.beneficiary}": True})
        if self.min_amount_inr:
            out.append({"max_amount_inr": {"$gte": int(self.min_amount_inr)}})
        return out

    def matches(self, md: dict) -> bool:                       # same logic for BM25 / catalog
        if self.sector and not md.get(f"sector_{self.sector}"):
            return False
        if self.beneficiary and not md.get(f"ben_{self.beneficiary}"):
            return False
        if self.min_amount_inr and md.get("max_amount_inr", -1) < self.min_amount_inr:
            return False
        return True


def facts_to_metadata(facts: dict) -> dict:
    """Flatten extracted facts into Chroma-compatible scalar metadata."""
    md: dict = {"has_facts": True, "scheme_type": facts.get("scheme_type") or "other"}
    for s in facts.get("sectors", []):
        md[f"sector_{s}"] = True
    for b in facts.get("beneficiaries", []):
        md[f"ben_{b}"] = True
    if facts.get("max_amount_inr") is not None:
        md["max_amount_inr"] = int(facts["max_amount_inr"])
    if facts.get("subsidy_percent") is not None:
        md["subsidy_percent"] = float(facts["subsidy_percent"])
    return md
