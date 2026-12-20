from app.retriever import QueryFilters, extract_filters, keyword_state, normalize_state

STATES = ["Goa", "Gujarat", "Tamil Nadu", "Dadra & Nagar Haveli and Daman & Diu", "Himachal Pradesh"]


class FakeLLM:
    """Mimics llm.with_structured_output(QueryFilters).invoke(...)"""

    def __init__(self, state=None, topic=None, boom=False):
        self.out, self.boom = QueryFilters(state=state, topic=topic), boom

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        if self.boom:
            raise RuntimeError("llm down")
        return self.out


def test_normalize_exact_and_case_insensitive():
    assert normalize_state("goa", STATES) == "Goa"
    assert normalize_state("Tamil Nadu.", STATES) == "Tamil Nadu"


def test_normalize_partial_union_territory_name():
    assert normalize_state("Daman", STATES) == "Dadra & Nagar Haveli and Daman & Diu"


def test_normalize_rejects_unknown_or_empty():
    assert normalize_state("Atlantis", STATES) is None
    assert normalize_state(None, STATES) is None and normalize_state("", STATES) is None


def test_keyword_state_prefers_longest_and_uses_word_boundaries():
    assert keyword_state("schemes in Himachal Pradesh for apple farmers", STATES) == "Himachal Pradesh"
    assert keyword_state("What about Goan beaches", STATES) is None      # 'Goan' != 'Goa'
    assert keyword_state("subsidy for farmers", STATES) is None


def test_llm_state_is_used_and_validated():
    f = extract_filters("fish vendor subsidy in goa?", STATES, FakeLLM(state="Goa", topic="fisheries"))
    assert (f.state, f.topic) == ("Goa", "fisheries")


def test_llm_hallucinated_state_is_dropped():
    assert extract_filters("any scheme?", STATES, FakeLLM(state="Narnia")).state is None


def test_null_topic_string_is_cleaned():
    assert extract_filters("any scheme?", STATES, FakeLLM(topic="null")).topic is None


def test_no_state_means_search_everywhere():
    assert extract_filters("tractor subsidy", STATES, FakeLLM(state=None)).state is None


def test_falls_back_to_keywords_when_llm_fails_or_missing():
    assert extract_filters("drip irrigation in Gujarat", STATES, FakeLLM(boom=True)).state == "Gujarat"
    assert extract_filters("drip irrigation in Gujarat", STATES, None).state == "Gujarat"


def test_intent_defaults_to_question_and_can_be_list():
    assert extract_filters("fish subsidy in Goa", STATES, FakeLLM(state="Goa")).intent == "question"
    llm = FakeLLM(state="Goa")
    llm.out = QueryFilters(state="Goa", intent="list")
    assert extract_filters("how many schemes in Goa?", STATES, llm).intent == "list"
