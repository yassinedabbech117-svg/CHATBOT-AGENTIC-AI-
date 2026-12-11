from functools import lru_cache
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


class Settings:
    def __init__(self) -> None:
        pdf_dir = Path(os.getenv("PDF_DIR", str(ROOT_DIR)))
        index_dir = Path(os.getenv("INDEX_DIR", str(ROOT_DIR / "data" / "index")))
        self.pdf_dir = (ROOT_DIR / pdf_dir).resolve() if not pdf_dir.is_absolute() else pdf_dir
        self.index_dir = (ROOT_DIR / index_dir).resolve() if not index_dir.is_absolute() else index_dir
        self.embedding_model = os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
        )
        self.local_embeddings_only = os.getenv("LOCAL_EMBEDDINGS_ONLY", "false").lower() == "true"
        self.groq_api_key = os.getenv("GROQ_API_KEY", "")
        self.groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self.semantic_min_score = float(os.getenv("SEMANTIC_MIN_SCORE", "0.20"))
        self.min_query_overlap = float(os.getenv("MIN_QUERY_OVERLAP", "0.20"))
        self.retrieval_candidates = int(os.getenv("RETRIEVAL_CANDIDATES", "20"))
        self.rrf_k = int(os.getenv("RRF_K", "60"))
        self.max_evidence_chars = int(os.getenv("MAX_EVIDENCE_CHARS", "18000"))
        self.cors_origins = [
            item.strip()
            for item in os.getenv("CORS_ORIGINS", "http://localhost:8000").split(",")
            if item.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
