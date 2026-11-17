"""Runtime settings, read from environment variables (and a local .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # optional
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover
    pass

os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _list(name: str, default: str) -> list[str]:
    return [x.strip() for x in _env(name, default).split(",") if x.strip()]


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("BOOKRAG_DATA_DIR", str(ROOT / "data" / "books"))))
    books: list[str] = field(default_factory=lambda: _list("BOOKRAG_BOOKS", ""))  # empty = every built book
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "BAAI/bge-m3"))
    rerank_model: str = field(default_factory=lambda: _env("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    rerank_pool: int = field(default_factory=lambda: int(_env("RERANK_POOL", "40")))
    rerank_max_length: int = field(default_factory=lambda: int(_env("RERANK_MAX_LENGTH", "512")))
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))
    # fp16 only helps GPUs with tensor cores (RTX 20xx+); on GTX 16xx it is ~4x slower than fp32.
    fp16: bool = field(default_factory=lambda: _env("FP16", "false").lower() == "true")
    # Gemini: first model is preferred; on quota/availability errors the next one is tried.
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY", ""))
    gemini_models: list[str] = field(
        default_factory=lambda: _list("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.8-flash,gemini-3.6-flash")
    )
    cache_db: Path = field(default_factory=lambda: Path(_env("BOOKRAG_CACHE_DB", str(ROOT / "data" / "cache.sqlite3"))))
    rate_limit_per_minute: int = field(default_factory=lambda: int(_env("RATE_LIMIT_PER_MINUTE", "6")))
    rate_limit_per_day: int = field(default_factory=lambda: int(_env("RATE_LIMIT_PER_DAY", "60")))
    allow_user_keys: bool = field(default_factory=lambda: _env("ALLOW_USER_KEYS", "true").lower() == "true")
    cors_origins: list[str] = field(default_factory=lambda: _list("CORS_ORIGINS", "http://localhost:5173"))
    serve_pdf_pages: bool = field(default_factory=lambda: _env("SERVE_PDF_PAGES", "true").lower() == "true")
    # Accounts (Google sign-in). Leave GOOGLE_CLIENT_ID empty to run without accounts.
    google_client_id: str = field(default_factory=lambda: _env("GOOGLE_CLIENT_ID", ""))
    session_secret: str = field(default_factory=lambda: _env("SESSION_SECRET", ""))
    require_login: bool = field(default_factory=lambda: _env("REQUIRE_LOGIN", "false").lower() == "true")
    allowed_emails: list[str] = field(default_factory=lambda: [e.lower() for e in _list("ALLOWED_EMAILS", "")])
    allowed_domains: list[str] = field(default_factory=lambda: [d.lower() for d in _list("ALLOWED_DOMAINS", "")])
    cookie_secure: bool = field(default_factory=lambda: _env("COOKIE_SECURE", "false").lower() == "true")
    accounts_db: Path = field(default_factory=lambda: Path(_env("BOOKRAG_ACCOUNTS_DB", str(ROOT / "data" / "accounts.sqlite3"))))
    # Neon / any Postgres: postgresql://user:pass@host/db?sslmode=require  (empty = local SQLite file above)
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", ""))
    # Emails that can open the admin page (#/admin)
    admin_emails: list[str] = field(default_factory=lambda: [e.lower() for e in _list("ADMIN_EMAILS", "")])

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


settings = Settings()
