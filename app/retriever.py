"""PIPELINE 2a - Retrieval: state filter -> hybrid (BM25 + vector) -> rerank -> gate -> parent expansion."""
import logging
import re
from collections import Counter
from typing import Literal
from dataclasses import dataclass, field

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from pydantic import BaseModel, Field

from . import store
from .config import settings
from .taxonomy import BENEFICIARY_HELP, SECTOR_HELP, Beneficiary, Facets, Sector
from .text_utils import tokenize

log = logging.getLogger("retriever")

# --------------------------------------------------------------------------- state filter

class QueryFilters(BaseModel):
    state: str | None = Field(None, description="Indian state/UT named in the question, else null")
    topic: str | None = Field(None, description="e.g. fisheries, crops, dairy, irrigation; else null")
    sector: Sector | None = Field(None, description="Main sector the question is about, else null")
    beneficiary: Beneficiary | None = Field(
        None, description="A specific beneficiary group named (sc, st, women, ...). null for plain 'farmers'")
    min_amount_inr: int | None = Field(
        None, description="Lower bound in rupees if the user asks for schemes giving MORE than an amount "
                          "(1 lakh = 100000), else null")
    search_terms: str | None = Field(
        None, description="Up to 10 extra keywords/synonyms that a government scheme document would use for "
                          "what the user asks (e.g. 'makhana' for 'fox nut', 'persons with disabilities divyang' "
                          "for 'handicapped', 'landless' for 'no property'). null if the question is already precise.")
    state_unknown: str | None = Field(None, exclude=True)   # a state/country was named but is not in the data
    intent: Literal["question", "list", "chitchat"] = Field(
        "question",
        description="'list' only if the user asks how many schemes exist or to list/enumerate them; "
                    "'chitchat' for greetings, thanks, goodbyes or questions about the assistant itself")


_STATE_PROMPT = (
    "Extract filters from the user's question about Indian government schemes. "
    "`state`: the Indian state or union territory the question is about (null if none is named; null for "
    "'India', 'central' or 'national'). "
    "`topic`: a short topic such as fisheries, crops, dairy, irrigation, seeds (null if unclear). "
    "`sector` and `beneficiary`: set ONLY when the question clearly names them. Sectors: {sector_help}. "
    "Beneficiaries: {beneficiary_help}. Do not set beneficiary for plain 'farmers'. "
    "`search_terms`: a few extra words a scheme document would use for the same need (synonyms, official terms); "
    "never add states or numbers. "
    "`min_amount_inr`: only for 'more than / above / at least <amount>' questions. "
    "`intent`: 'list' ONLY when the user asks how many schemes there are, or to list/enumerate/show all "
    "schemes (for a state or topic); 'chitchat' for greetings, thanks, goodbyes, or questions about who/what you are; "
    "otherwise 'question' (e.g. asking about a benefit, amount, eligibility). "
    "Known states: {states}. Use the exact spelling from that list."
)


_NOT_A_STATE = {"india", "central", "national", "all", "all india", "none", "null", "centre", "union"}


def normalize_state(candidate: str | None, known_states: list[str]) -> str | None:
    """Map an LLM/user supplied state name onto a state that exists in the index."""
    if not candidate:
        return None
    c = re.sub(r"[^a-z& ]", "", candidate.lower()).strip()
    if not c:
        return None
    by_lower = {s.lower(): s for s in known_states}
    if c in by_lower:
        return by_lower[c]
    for low, original in by_lower.items():          # e.g. "Daman" -> "Dadra & Nagar Haveli and Daman & Diu"
        if c in low.split() or low in c:
            return original
    return None


def keyword_state(question: str, known_states: list[str]) -> str | None:
    """Deterministic fallback: a known state name appears verbatim in the question."""
    q = f" {question.lower()} "
    for s in sorted(known_states, key=len, reverse=True):
        if re.search(rf"\b{re.escape(s.lower())}\b", q):
            return s
    return None


def extract_filters(question: str, known_states: list[str], llm: BaseChatModel | None) -> QueryFilters:
    """LLM extraction (validated against known states), keyword match if the LLM is unavailable."""
    if llm is not None:
        try:
            out = llm.with_structured_output(QueryFilters).invoke([
                SystemMessage(_STATE_PROMPT.format(
                    states=", ".join(sorted(known_states)), sector_help=SECTOR_HELP,
                    beneficiary_help=BENEFICIARY_HELP)),
                HumanMessage(question),
            ])
            state = normalize_state(out.state, known_states)
            named_unknown = None
            if (out.state and not state and not keyword_state(question, known_states)
                    and out.state.strip().lower() not in _NOT_A_STATE):
                named_unknown = out.state.strip()
            topic = None if (out.topic or "").strip().lower() in ("", "null", "none") else out.topic
            sector = None if out.sector == "other" else out.sector       # catch-all label is not a filter
            min_amount = out.min_amount_inr if (out.min_amount_inr or 0) > 0 else None
            return QueryFilters(state=state or keyword_state(question, known_states), topic=topic,
                                intent=out.intent, sector=sector, beneficiary=out.beneficiary,
                                min_amount_inr=min_amount, state_unknown=named_unknown,
                                search_terms=(out.search_terms or "").strip()[:160] or None)
        except Exception as e:                      # noqa: BLE001 - never fail a query on this step
            log.warning("State extraction failed (%s); using keyword fallback", e)
    return QueryFilters(state=keyword_state(question, known_states))

# --------------------------------------------------------------------------- retrievers

class ScoredVectorRetriever(BaseRetriever):
    """Chroma search that records the cosine relevance in metadata['vector_score']."""

    vectorstore: object
    k: int = 8
    where: dict | None = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        hits = self.vectorstore.similarity_search_with_relevance_scores(query, k=self.k, filter=self.where)
        return [Document(page_content=d.page_content, metadata={**d.metadata, "vector_score": s}) for d, s in hits]


@dataclass
class RetrievalResult:
    matched: bool
    filters: QueryFilters
    top_score: float = 0.0
    chunks: list[Document] = field(default_factory=list)     # reranked top-N chunks
    schemes: list[dict] = field(default_factory=list)        # parent-expanded context, <= max_schemes
    facets: Facets = Facets()                                # structured filters actually applied
    relaxed: bool = False                                    # facet filter returned nothing useful -> retried without


class SchemeRetriever:
    def __init__(self, llm: BaseChatModel | None = None) -> None:
        if not store.index_exists():
            raise SystemExit("No index found. Run: python -m app.ingest")
        self.llm = llm
        self.vectorstore = store.get_vectorstore()
        self.chunks = store.load_chunks()
        self.known_states = sorted({c.metadata["state"] for c in self.chunks
                                    if c.metadata["scope"] == "state" and c.metadata["state"]})
        self._by_section: dict[tuple[str, str], list[Document]] = {}
        for c in self.chunks:
            self._by_section.setdefault((c.metadata["scheme_id"], c.metadata["section"]), []).append(c)
        for parts in self._by_section.values():
            parts.sort(key=lambda d: d.metadata["part"])
        self._catalog: dict[str, dict] = {}                 # one entry per scheme, for list/count questions
        for c in self.chunks:
            m = c.metadata
            e = self._catalog.setdefault(m["scheme_id"], {
                "scheme": m["scheme"], "state": m["state"], "url": m["url"], "scope": m["scope"], "text": "",
                "meta": m})
            e["text"] += c.page_content.lower()
        self.has_facts = any(e["meta"].get("has_facts") for e in self._catalog.values())
        self._bm25_cache: dict[tuple, BM25Retriever | None] = {}
        self._reranker = _build_reranker(settings.reranker)

    # -- building blocks ------------------------------------------------------
    def _bm25(self, state: str | None, facets: Facets) -> BM25Retriever | None:
        key = (state, facets)
        if key not in self._bm25_cache:
            pool = [c for c in self.chunks
                    if (state is None or c.metadata["state"] == state or c.metadata["scope"] == "central")
                    and facets.matches(c.metadata)]
            self._bm25_cache[key] = (BM25Retriever.from_documents(pool, k=settings.k_each, preprocess_func=tokenize)
                                     if pool else None)
        return self._bm25_cache[key]

    def _vector(self, state: str | None, facets: Facets) -> ScoredVectorRetriever:
        clauses = ([{"$or": [{"state": state}, {"scope": "central"}]}] if state else []) + facets.clauses()
        where = None if not clauses else clauses[0] if len(clauses) == 1 else {"$and": clauses}
        return ScoredVectorRetriever(vectorstore=self.vectorstore, k=settings.k_each, where=where)

    def search(self, query: str, mode: str = "hybrid", state: str | None = None,
               facets: Facets | None = None) -> list[Document]:
        """Ranked chunks for one retrieval strategy: 'vector' | 'bm25' | 'hybrid'."""
        facets = facets or Facets()
        bm25 = self._bm25(state, facets)
        if mode == "bm25":
            return bm25.invoke(query) if bm25 else []
        vector = self._vector(state, facets)
        if mode == "vector":
            return vector.invoke(query)
        if bm25 is None:
            return vector.invoke(query)
        ensemble = EnsembleRetriever(      # vector first so merged docs keep their vector_score
            retrievers=[vector, bm25], weights=[settings.vector_weight, settings.bm25_weight])
        return ensemble.invoke(query)

    # -- full pipeline --------------------------------------------------------
    def retrieve(self, query: str, filters: QueryFilters | None = None) -> RetrievalResult:
        filters = filters or extract_filters(query, self.known_states, self.llm)
        # sector/beneficiary narrow the search (min_amount is only used for list/count questions)
        facets = (Facets(filters.sector, filters.beneficiary)
                  if (self.has_facts and settings.facet_retrieval) else Facets())
        result = self._retrieve_once(query, filters, facets)
        if facets.any() and not result.matched:
            # An LLM tag can be wrong: never let a facet filter hide the answer -> retry without it.
            log.info("facet filter %s found nothing relevant; retrying without it", facets)
            result = self._retrieve_once(query, filters, Facets())
            result.relaxed = True
        return result

    @staticmethod
    def expanded(query: str, filters: QueryFilters) -> str:
        """Original question + synonym keywords (helps BM25 and the embedding when wording differs)."""
        return f"{query} {filters.search_terms}" if (settings.query_expansion and filters.search_terms) else query

    def _retrieve_once(self, query: str, filters: QueryFilters, facets: Facets) -> RetrievalResult:
        merged = self.search(self.expanded(query, filters), "hybrid", filters.state, facets)
        if not merged:
            return RetrievalResult(False, filters, facets=facets)

        if self._reranker:
            ranked = self._reranker(query, merged)[: settings.rerank_top_n]
            top_score, threshold = ranked[0].metadata["rerank_score"], settings.min_rerank_score
        else:
            ranked = merged[: settings.rerank_top_n]
            top_score = max((d.metadata.get("vector_score", 0.0) for d in merged), default=0.0)
            threshold = settings.min_vector_score
        log.info("filters=%s facets=%s top_score=%.3f threshold=%.2f", filters, facets, top_score, threshold)
        if top_score < threshold:
            return RetrievalResult(False, filters, top_score, facets=facets)
        return RetrievalResult(True, filters, top_score, ranked, self.expand(ranked), facets)

    def list_schemes(self, filters: QueryFilters) -> dict:
        """Exact catalog lookup (no search). Uses the extracted facts when available, else a keyword match."""
        facets = Facets(filters.sector, filters.beneficiary, filters.min_amount_inr)
        if facets.any() and self.has_facts:
            entries, method = [e for e in self._catalog.values() if facets.matches(e["meta"])], "facets"
        else:
            word = (filters.topic or filters.sector or "").replace("_", " ").strip().lower()[:4]   # 'fisheries' -> 'fish'
            entries = [e for e in self._catalog.values() if not word or word in e["text"]]
            method = "keyword" if word else "all"
        if filters.state is None:
            by_state = Counter(e["state"] or "Central / not specified" for e in entries)
            return {"total": len(entries), "by_state": by_state.most_common(), "state_schemes": [],
                    "central": [], "method": method}
        state_schemes = sorted((e for e in entries if e["state"] == filters.state), key=lambda e: e["scheme"])
        central = sorted((e for e in entries if e["scope"] == "central"), key=lambda e: e["scheme"])
        return {"total": len(state_schemes), "by_state": [], "state_schemes": state_schemes,
                "central": central, "method": method}

    def expand(self, ranked: list[Document]) -> list[dict]:
        """Parent expansion: top schemes, each with the full text of its relevant sections."""
        order: dict[str, dict] = {}
        for c in ranked:
            md = c.metadata
            entry = order.setdefault(md["scheme_id"], {
                "scheme_id": md["scheme_id"], "scheme": md["scheme"], "state": md["state"],
                "url": md["url"], "sections": []})
            if md["section"] not in entry["sections"]:
                entry["sections"].append(md["section"])
        out = []
        for rank, entry in enumerate(list(order.values())[: settings.max_schemes]):
            wanted = list(entry["sections"])                       # sections that ranked first (get the budget first)
            if rank == 0 and settings.full_sections_for_top_scheme:
                wanted += [sec for sec in ("eligibility", "documents_required", "application_process",
                                           "benefits", "details", "exclusions")
                           if sec not in wanted and (entry["scheme_id"], sec) in self._by_section]
            budget, texts = settings.max_context_chars_per_scheme, {}
            for section in wanted:
                body = []
                for part in self._by_section[(entry["scheme_id"], section)]:
                    text = part.page_content.split("\n", 1)[1]            # drop the repeated header
                    if budget - len(text) < 0 and body:
                        break
                    body.append(text)
                    budget -= len(text)
                texts[section] = "\n".join(body)
            entry["sections"] = sorted(texts, key=store.SECTION_ORDER.index)
            entry["texts"] = {sec: texts[sec] for sec in entry["sections"]}
            out.append(entry)
        return out

# --------------------------------------------------------------------------- rerankers (optional)

def _build_reranker(kind: str):
    kind = kind.lower()
    if kind in ("", "none"):
        return None
    if kind == "bge":
        from sentence_transformers import CrossEncoder     # pip install -r requirements-optional.txt

        model = CrossEncoder("BAAI/bge-reranker-base")

        def rerank(query: str, docs: list[Document]) -> list[Document]:
            import math
            scores = model.predict([(query, d.page_content) for d in docs])
            return _sorted_with_scores(docs, [1 / (1 + math.exp(-float(s))) for s in scores])
        return rerank
    if kind == "cohere":
        import cohere

        client = cohere.ClientV2(settings.cohere_api_key.get_secret_value())

        def rerank(query: str, docs: list[Document]) -> list[Document]:
            res = client.rerank(model="rerank-v3.5", query=query,
                                documents=[d.page_content for d in docs], top_n=len(docs))
            return _sorted_with_scores([docs[r.index] for r in res.results],
                                       [r.relevance_score for r in res.results])
        return rerank
    raise ValueError(f"Unsupported RERANKER: {kind}")


def _sorted_with_scores(docs: list[Document], scores: list[float]) -> list[Document]:
    pairs = sorted(zip(docs, scores), key=lambda p: p[1], reverse=True)
    return [Document(page_content=d.page_content, metadata={**d.metadata, "rerank_score": s}) for d, s in pairs]
