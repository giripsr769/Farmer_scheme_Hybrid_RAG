from app.text_utils import clean_text, is_heading, split_section, tokenize


def test_clean_strips_invisible_and_normalises_whitespace():
    raw = "\ufeffHello\u200b  world\r\n\r\n\r\n\r\nSecond\u00a0line   \n"
    assert clean_text(raw) == "Hello world\n\nSecond line"


def test_clean_keeps_amounts_and_percentages():
    raw = "60% subsidy, limited to ₹12,000, on a unit cost of ₹20,000."
    assert clean_text(raw) == raw


def test_clean_handles_none_and_empty():
    assert clean_text(None) == "" and clean_text("  \n\ufeff\n ") == ""


def test_heading_detection():
    assert is_heading("For General Category")
    assert not is_heading("50% subsidy, limited to ₹10,000, on a unit cost of ₹20,000.")
    assert not is_heading("S. No.\tCategory\tCost")


def test_short_section_is_one_chunk():
    text = "For General Category\n50% subsidy, limited to ₹10,000.\nFor SC/ST/Woman Category\n60% subsidy, limited to ₹12,000."
    assert split_section(text, 1500) == [text]


def test_amount_never_split_from_its_condition():
    blocks = [f"For Category {i}\n{i}% subsidy, limited to ₹{i * 1000:,}, on a unit cost of ₹99,000." for i in range(1, 40)]
    chunks = split_section("\n".join(blocks), 400)
    assert len(chunks) > 1
    for chunk in chunks:
        assert max(len(c) for c in chunks) <= 400
        lines = chunk.split("\n")
        for i, line in enumerate(lines):
            if line.startswith("For Category"):
                assert i + 1 < len(lines) and "subsidy" in lines[i + 1]   # heading keeps its amount
            if "subsidy" in line:
                assert i > 0 and lines[i - 1].startswith("For Category")  # amount keeps its heading
    assert sum(c.count("subsidy") for c in chunks) == 39                  # nothing lost


def test_oversized_unit_repeats_lead_heading():
    unit = "Rate of Assistance:\n" + "\n".join(f"Item {i}: Rs. {i} lakh per unit available." for i in range(60))
    chunks = split_section(unit, 500)
    assert len(chunks) > 1 and all(c.startswith("Rate of Assistance:") for c in chunks)


def test_tokenize_keeps_rupee_and_percent():
    assert tokenize("Get 60% up to ₹12,000") == ["get", "60%", "up", "to", "₹12", "000"]
