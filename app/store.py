"""The contract between the ingestion and query pipelines: ingestion writes, retrieval reads."""
import json

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .config import settings
from .models import get_embeddings

CHUNKS_FILE = settings.index_dir / "chunks.jsonl"     # feeds BM25 + parent expansion
CHROMA_DIR = settings.index_dir / "chroma"
SECTION_ORDER = [
    "details", "benefits", "eligibility", "exclusions",
    "application_process", "documents_required", "faq",
]


def index_exists() -> bool:
    return CHUNKS_FILE.exists() and CHROMA_DIR.exists()


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def save_chunks(chunks: list[Document]) -> None:
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"text": c.page_content, "metadata": c.metadata},
                               ensure_ascii=False) + "\n")


def load_chunks() -> list[Document]:
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [Document(page_content=r["text"], metadata=r["metadata"])
                for r in map(json.loads, f)]
