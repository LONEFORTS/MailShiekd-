"""Application configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    secret_key: str
    database_url: str
    model_path: Path
    metrics_path: Path
    max_input_chars: int
    debug: bool
    env: str

    @classmethod
    def from_env(cls) -> "Config":
        env = os.environ.get("FLASK_ENV", "development").lower()
        return cls(
            secret_key=os.environ.get("SECRET_KEY", "dev-secret-change-me"),
            database_url=os.environ.get("DATABASE_URL", f"sqlite:///{REPO_ROOT / 'mailshield.db'}"),
            model_path=Path(os.environ.get("MODEL_PATH", REPO_ROOT / "models" / "spam_pipeline.joblib")),
            metrics_path=Path(os.environ.get("METRICS_PATH", REPO_ROOT / "models" / "metrics.json")),
            max_input_chars=int(os.environ.get("MAX_INPUT_CHARS", "20000")),
            debug=env == "development",
            env=env,
        )


config = Config.from_env()