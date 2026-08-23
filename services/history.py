"""SQLite-backed prediction history."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from app.config import config


_LOCK = threading.Lock()


def _db_path() -> Path:
    url = config.database_url
    if url.startswith("sqlite:///"):
        return Path(url.replace("sqlite:///", "", 1))
    raise RuntimeError(f"Unsupported DATABASE_URL: {url}")


@contextmanager
def _connect():
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    with _LOCK, _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                subject_preview TEXT,
                sender_preview TEXT,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                spam_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                risk_score REAL NOT NULL,
                processing_ms REAL NOT NULL,
                char_count INTEGER NOT NULL,
                body_excerpt TEXT
            )
            """
        )
        conn.commit()


def record_prediction(
    *,
    subject: str,
    sender: str,
    body: str,
    label: str,
    confidence: float,
    spam_probability: float,
    risk_level: str,
    risk_score: float,
    processing_ms: float,
) -> int:
    created_at = datetime.now(timezone.utc).isoformat()
    excerpt = (body or "").strip().replace("\n", " ")
    if len(excerpt) > 140:
        excerpt = excerpt[:137] + "..."
    subject_preview = (subject or "").strip()[:80] or None
    sender_preview = (sender or "").strip()[:80] or None
    with _LOCK, _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                created_at, subject_preview, sender_preview, label,
                confidence, spam_probability, risk_level, risk_score,
                processing_ms, char_count, body_excerpt
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                subject_preview,
                sender_preview,
                label,
                float(confidence),
                float(spam_probability),
                risk_level,
                float(risk_score),
                float(processing_ms),
                len(body or ""),
                excerpt,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_predictions(limit: int = 50, label: str | None = None) -> list[dict]:
    query = "SELECT * FROM predictions"
    params: list = []
    if label:
        query += " WHERE label = ?"
        params.append(label)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    with _connect() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def compute_stats() -> dict:
    with _connect() as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()["c"]
        if total == 0:
            return {
                "total": 0,
                "spam": 0,
                "ham": 0,
                "spam_rate": 0.0,
                "avg_confidence": 0.0,
                "avg_processing_ms": 0.0,
                "risk_distribution": {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0},
                "recent": [],
            }
        spam = conn.execute(
            "SELECT COUNT(*) AS c FROM predictions WHERE label='spam'"
        ).fetchone()["c"]
        ham = total - spam
        avg_conf = conn.execute(
            "SELECT AVG(confidence) AS v FROM predictions"
        ).fetchone()["v"] or 0.0
        avg_ms = conn.execute(
            "SELECT AVG(processing_ms) AS v FROM predictions"
        ).fetchone()["v"] or 0.0
        risk_rows = conn.execute(
            "SELECT risk_level, COUNT(*) AS c FROM predictions GROUP BY risk_level"
        ).fetchall()
        risk_dist = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        for row in risk_rows:
            risk_dist[row["risk_level"]] = row["c"]
        recent_rows = conn.execute(
            """
            SELECT id, created_at, subject_preview, sender_preview, label,
                   confidence, spam_probability, risk_level, processing_ms
            FROM predictions ORDER BY id DESC LIMIT 8
            """
        ).fetchall()
        recent = [dict(row) for row in recent_rows]
    return {
        "total": total,
        "spam": spam,
        "ham": ham,
        "spam_rate": spam / total if total else 0.0,
        "avg_confidence": float(avg_conf),
        "avg_processing_ms": float(avg_ms),
        "risk_distribution": risk_dist,
        "recent": recent,
    }


def clear_history() -> int:
    with _LOCK, _connect() as conn:
        cur = conn.execute("DELETE FROM predictions")
        conn.commit()
        return cur.rowcount