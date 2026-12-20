"""All settings in one place; everything is overridable from .env / environment."""
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # --- providers (swap "openai" <-> "ollama") ---
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    openai_api_key: SecretStr = SecretStr("")
    ollama_base_url: str = "http://localhost:11434"

    # --- data / index ---
    data_path: Path = ROOT / "data" / "docs" / "agriculture_schemes_details.txt"
    faq_answers_path: Path = ROOT / "data" / "faq_answers.json"  # optional, see scripts/
    facts_path: Path = ROOT / "data" / "scheme_facts.json"          # output of python -m app.extract
    index_dir: Path = ROOT / "index"
    collection_name: str = "schemes"

    # --- chunking ---
    max_chunk_chars: int = 1500

    # --- retrieval ---
    bm25_weight: float = 0.4
    vector_weight: float = 0.6
    k_each: int = 8
    rerank_top_n: int = 5
    max_schemes: int = 3
    max_context_chars_per_scheme: int = 8000
    full_sections_for_top_scheme: bool = True   # top scheme gets eligibility/documents/steps/benefits, not only hits
    min_vector_score: float = 0.40    # cosine relevance gate (no reranker)
    min_rerank_score: float = 0.05    # gate when a reranker is on
    query_expansion: bool = False     # add LLM-suggested synonym keywords to the search query
    facet_retrieval: bool = False     # narrow normal-question search by LLM-extracted sector/beneficiary (see README)
    reranker: str = "none"            # none | bge | cohere
    cohere_api_key: SecretStr = SecretStr("")

    # --- chat / api ---
    history_turns: int = 3
    cors_origins: list[str] = ["http://localhost:4200"]

    # --- guardrails ---
    guardrails_enabled: bool = True
    number_check_action: str = "warn"   # warn: append a warning | block: replace with "No matching scheme found"
    rate_limit_requests: int = 20       # per client IP ...
    rate_limit_window_s: int = 60       # ... per this many seconds


settings = Settings()
