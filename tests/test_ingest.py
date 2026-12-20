import json

from app.ingest import build_chunks, is_central, load_schemes, scheme_id

SCHEME = {
    "name": "Fish Vendor Aid", "url": "https://www.myscheme.gov.in/schemes/fva", "state": "Goa",
    "details": "\ufeffAid for vendors.", "benefits": "For General Category\n50% subsidy, limited to ₹10,000.",
    "eligibility": "Registered vendor.", "exclusions": "", "application_process": "Apply offline.",
    "documents_required": "Aadhaar", "faqs": "Who can apply?\n\nWhat is the limit?", "sources": "Guidelines",
}


def write(tmp_path, content):
    p = tmp_path / "s.txt"
    p.write_text(content, encoding="utf-8")
    return p


def test_loads_json_array_and_bom(tmp_path):
    p = write(tmp_path, "\ufeff" + json.dumps([SCHEME]))
    assert [s.name for s in load_schemes(p)] == ["Fish Vendor Aid"]


def test_loads_json_lines(tmp_path):
    other = {**SCHEME, "url": "https://x/other", "name": "Other"}
    p = write(tmp_path, json.dumps(SCHEME) + "\n" + json.dumps(other) + "\n")
    assert len(load_schemes(p)) == 2


def test_skips_invalid_and_duplicate_records(tmp_path):
    p = write(tmp_path, json.dumps([SCHEME, SCHEME, {"state": "Goa"}]))
    assert len(load_schemes(p)) == 1


def test_one_chunk_per_nonempty_section_and_faqs_not_indexed():
    chunks = build_chunks(load_schemes_from([SCHEME]))
    assert [c.metadata["section"] for c in chunks] == [
        "details", "benefits", "eligibility", "application_process", "documents_required"]
    assert not any("Who can apply" in c.page_content for c in chunks)   # question-only faqs skipped


def test_header_and_metadata():
    chunk = build_chunks(load_schemes_from([SCHEME]))[1]
    assert chunk.page_content.startswith("Scheme: Fish Vendor Aid | State: Goa | Section: benefits\n")
    assert "50% subsidy, limited to ₹10,000." in chunk.page_content
    md = chunk.metadata
    assert (md["scheme"], md["state"], md["section"], md["url"]) == (
        "Fish Vendor Aid", "Goa", "benefits", SCHEME["url"])
    assert md["scheme_id"] == scheme_id(SCHEME["url"]) and md["scope"] == "state"


def test_cleaning_applied_to_chunks():
    assert "\ufeff" not in build_chunks(load_schemes_from([SCHEME]))[0].page_content


def test_scheme_id_is_stable_and_ids_deterministic():
    assert scheme_id("https://a/b") == scheme_id("https://a/b") != scheme_id("https://a/c")
    ids1 = [c.metadata["chunk_id"] for c in build_chunks(load_schemes_from([SCHEME]))]
    ids2 = [c.metadata["chunk_id"] for c in build_chunks(load_schemes_from([SCHEME]))]
    assert ids1 == ids2 and len(set(ids1)) == len(ids1)


def test_faq_answers_are_indexed_when_provided():
    faq = {SCHEME["url"]: [{"question": "Who can apply?", "answer": "Registered fish vendors."}]}
    chunks = build_chunks(load_schemes_from([SCHEME]), faq)
    assert any(c.metadata["section"] == "faq" and "Registered fish vendors." in c.page_content for c in chunks)


def test_central_scope():
    assert is_central("") and is_central("Ministry Of Agriculture and Farmers Welfare")
    assert not is_central("Goa")


def load_schemes_from(records):
    from app.schemas import Scheme
    return [Scheme.model_validate(r) for r in records]
