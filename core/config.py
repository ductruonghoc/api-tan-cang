"""
core/config.py
Application settings loaded from environment / .env file.
All path helpers return Path objects ready for os.makedirs / open().
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────────────────────
    APP_NAME: str = "EOffice RAG API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"
    
    # ── Authentication ──────────────────────────────────────────────────────────
    SECRET_KEY: str = ""
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # ── Paths ────────────────────────────────────────────────────────────────
    DATA_DIR: Path = Path("./data")
    MEDIA_DIR: Path = Path("./media")
    DB_PATH: Path = Path("./db/rag.db")
    FAISS_INDEX_PATH: Path = Path("./faiss_store/index.faiss")
    FAISS_MAPPING_PATH: Path = Path("./faiss_store/id_map.json")

    # ── Embedding ────────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "dangvantuan/vietnamese-embedding"
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_DIM: int = 768
    EMBEDDING_MAX_LENGTH: int = 512

    # ── Chunking ─────────────────────────────────────────────────────────────
    PARENT_CHUNK_SIZE: int = 1000
    PARENT_CHUNK_OVERLAP: int = 150
    CHILD_CHUNK_SIZE: int = 128
    CHILD_CHUNK_OVERLAP: int = 25

    # ── FAISS ────────────────────────────────────────────────────────────────
    FAISS_TOP_K: int = 10
    PARENT_CONTEXT_TOP_N: int = 4

    # ── LLM ──────────────────────────────────────────────────────────────────
    LLM_PROVIDER: str = "openai"          # gemini | ollama | openai | groq
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api2.eonsr.thatnghiep.dev/v1"
    OPENAI_MODEL: str = "gemini-3-flash-preview"
    OPENAI_ROUTER_MODEL: str = "gemini-3-flash-preview"
    OPENAI_GENERATOR_MODEL: str = "gemini-3-flash-preview"
    GEMINI_API_KEY: str = ""
    GEMINI_ROUTER_MODEL: str = "gemini-3-flash-preview"
    GEMINI_GENERATOR_MODEL: str = "gemini-3-flash-preview"
    GEMINI_OCR_MODEL: str = "gemini-3-flash-preview"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama4scout"
    GROQ_API_KEY: str = ""
    GROQ_ROUTER_MODEL: str = "llama-3.3-70b-specdec"
    GROQ_GENERATOR_MODEL: str = "meta-llama/llama-4-scout-17b-16e-instruct"

    # Chutes LLM
    CHUTES_API_KEY: str = Field(
        default="",
        description="Chutes API key for LLM access"
    )
    CHUTES_BASE_URL: str = Field(
        default="https://llm.chutes.ai/v1",
        description="Chutes LLM base URL"
    )
    CHUTES_MODEL: str = Field(
        default="Qwen/Qwen3-32B-TEE",
        description="Chutes model name"
    )

    # ── Query strategies ─────────────────────────────────────────────────────
    ENABLE_HYDE: bool = True
    ENABLE_QUERY_DECOMPOSITION: bool = False
    QUERY_MAX_TOKENS: int = 400

    # ── Redis ────────────────────────────────────────────────────────────────
    REDIS_ENABLED: bool = False
    REDIS_URL: str = "redis://localhost:6379"
    REDIS_TTL_SECONDS: int = 86400
    CACHE_SIMILARITY_THRESHOLD: float = 0.90

    # ── Ingest defaults ───────────────────────────────────────────────────────
    DEFAULT_OWNER_ID: int = 1
    DEFAULT_ORGANIZATION_ID: int = 1
    DEFAULT_CATEGORY: str = "general"

    # ── SharePoint Sync ──────────────────────────────────────
    SP_TENANT_ID:     str  = ""   # Azure AD Tenant ID (GUID)
    SP_CLIENT_ID:     str  = ""   # Azure AD App (client) ID
    SP_CLIENT_SECRET: str  = ""   # Azure AD App client secret
    SP_SITE_URL:      str  = ""   # e.g. https://contoso.sharepoint.com/sites/EOffice
    SP_ROOT_FOLDER:   str  = "/Shared Documents"  # Folder path inside the site drive
    
    MAX_BATCH_RETRIES: int = 3
    PAGE_BATCH_SIZE: int = 5

    # ── Derived helpers ───────────────────────────────────────────────────────
    @property
    def sqlite_url(self) -> str:
        return f"sqlite+aiosqlite:///{self.DB_PATH}"

    @property
    def sqlite_sync_url(self) -> str:
        """Synchronous URL needed for Alembic / table creation."""
        return f"sqlite:///{self.DB_PATH}"

    @field_validator("EMBEDDING_DEVICE")
    @classmethod
    def validate_device(cls, v: str) -> str:
        allowed = {"cpu", "cuda", "mps"}
        if v not in allowed:
            raise ValueError(f"EMBEDDING_DEVICE must be one of {allowed}")
        return v

    @field_validator("LLM_PROVIDER")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        allowed = {"gemini", "ollama", "openai", "groq"}
        if v not in allowed:
            raise ValueError(f"LLM_PROVIDER must be one of {allowed}")
        return v

    def ensure_dirs(self) -> None:
        """Create all required directories if they don't exist."""
        dirs_to_create = [
            self.DATA_DIR,
            self.MEDIA_DIR,
            self.DB_PATH.parent,
            self.FAISS_INDEX_PATH.parent,
        ]
        for p in dirs_to_create:
            # Convert to Path object explicitly
            Path(p).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    s = Settings()
    s.ensure_dirs()
    return s
