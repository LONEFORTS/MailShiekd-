"""MailShield ML predictor.

Loads the trained TF-IDF + LogisticRegression pipeline and exposes a
``predict_email`` function used by both the web routes and the JSON API.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import joblib


URL_PATTERN = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"\b(?:\+?\d[\d\s().-]{7,}\d)\b")
CURRENCY_PATTERN = re.compile(r"[$€£¥]\s?\d|\b(?:free|won|winner|prize|cash)\b", re.IGNORECASE)
URGENT_KEYWORDS = {
    "urgent", "act now", "limited time", "immediate", "expires", "hurry", "today only",
    "last chance", "final notice", "instant", "asap",
}
PROMO_KEYWORDS = {
    "free", "winner", "won", "prize", "cash", "discount", "offer", "deal",
    "buy now", "order now", "click", "visit", "subscribe", "guaranteed",
    "congratulations", "reward", "gift", "voucher", "promotion",
}


@dataclass
class HeuristicSignals:
    urls: list[str]
    phones: list[str]
    uppercase_ratio: float
    currency_hits: int
    urgency_hits: int
    promo_hits: int
    exclamation_ratio: float
    suspicious_tokens: list[tuple[str, float]]

    def as_dict(self) -> dict:
        return {
            "urls": self.urls,
            "phones": self.phones,
            "uppercase_ratio": self.uppercase_ratio,
            "currency_hits": self.currency_hits,
            "urgency_hits": self.urgency_hits,
            "promo_hits": self.promo_hits,
            "exclamation_ratio": self.exclamation_ratio,
            "suspicious_tokens": [
                {"token": token, "weight": round(weight, 4)}
                for token, weight in self.suspicious_tokens
            ],
        }


@dataclass
class PredictionResult:
    label: str
    is_spam: bool
    spam_probability: float
    ham_probability: float
    confidence: float
    risk_level: str
    risk_score: float
    ml_signals: dict
    heuristic_signals: HeuristicSignals
    processing_ms: float
    pipeline: str

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "is_spam": self.is_spam,
            "spam_probability": round(self.spam_probability, 4),
            "ham_probability": round(self.ham_probability, 4),
            "confidence": round(self.confidence, 4),
            "risk_level": self.risk_level,
            "risk_score": round(self.risk_score, 4),
            "processing_ms": round(self.processing_ms, 2),
            "pipeline": self.pipeline,
            "ml_signals": self.ml_signals,
            "heuristic_signals": self.heuristic_signals.as_dict(),
        }


@lru_cache(maxsize=1)
def load_pipeline(model_path: str):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained pipeline not found at {path}. Run `python -m training.train_model` first."
        )
    return joblib.load(path)


def _assemble_text(subject: str, sender: str, body: str) -> str:
    parts = [subject.strip(), sender.strip(), body.strip()]
    return "\n".join(part for part in parts if part)


def _compute_heuristics(text: str, pipeline) -> HeuristicSignals:
    urls = URL_PATTERN.findall(text)[:10]
    phones = PHONE_PATTERN.findall(text)[:5]
    letters = [c for c in text if c.isalpha()]
    uppercase_ratio = (
        sum(1 for c in letters if c.isupper()) / len(letters) if letters else 0.0
    )
    exclamations = text.count("!")
    exclamation_ratio = exclamations / max(len(text), 1)
    lower = text.lower()
    urgency_hits = sum(1 for kw in URGENT_KEYWORDS if kw in lower)
    promo_hits = sum(1 for kw in PROMO_KEYWORDS if kw in lower)
    currency_hits = len(CURRENCY_PATTERN.findall(text))

    suspicious_tokens = _top_spam_tokens(text, pipeline, top_k=8)

    return HeuristicSignals(
        urls=urls,
        phones=phones,
        uppercase_ratio=round(uppercase_ratio, 4),
        currency_hits=currency_hits,
        urgency_hits=urgency_hits,
        promo_hits=promo_hits,
        exclamation_ratio=round(exclamation_ratio, 4),
        suspicious_tokens=suspicious_tokens,
    )


def _top_spam_tokens(text: str, pipeline, top_k: int = 8) -> list[tuple[str, float]]:
    """Return tokens in ``text`` with the strongest positive model weights."""
    try:
        vectorizer = pipeline.named_steps["vectorizer"]
        classifier = pipeline.named_steps["classifier"]
    except AttributeError:
        return []
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    try:
        X = vectorizer.transform([text])
    except Exception:
        return []
    indices = X.nonzero()[1]
    scored = [(feature_names[i], float(coefs[i])) for i in indices if coefs[i] > 0]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def _risk_level(spam_probability: float, heuristics: HeuristicSignals) -> tuple[str, float]:
    """Combine ML probability with heuristic pressure into a 0..1 risk score."""
    pressure = (
        heuristics.urgency_hits * 0.05
        + heuristics.promo_hits * 0.04
        + heuristics.currency_hits * 0.06
        + min(len(heuristics.urls), 5) * 0.04
        + min(heuristics.uppercase_ratio, 0.5) * 0.2
        + min(heuristics.exclamation_ratio * 20, 0.2)
    )
    pressure = min(pressure, 0.5)
    risk_score = min(1.0, 0.65 * spam_probability + 0.35 * (spam_probability + pressure) / 2)
    if risk_score >= 0.85:
        return "CRITICAL", risk_score
    if risk_score >= 0.65:
        return "HIGH", risk_score
    if risk_score >= 0.4:
        return "MEDIUM", risk_score
    return "LOW", risk_score


def predict_email(subject: str, sender: str, body: str, model_path: str) -> PredictionResult:
    import time

    pipeline = load_pipeline(model_path)
    text = _assemble_text(subject, sender, body)
    if not text.strip():
        raise ValueError("Email content is empty.")

    start = time.perf_counter()
    proba = pipeline.predict_proba([text])[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    classes = list(pipeline.classes_)
    ham_index = classes.index("ham") if "ham" in classes else 0
    spam_index = classes.index("spam") if "spam" in classes else 1
    spam_probability = float(proba[spam_index])
    ham_probability = float(proba[ham_index])

    heuristics = _compute_heuristics(text, pipeline)
    risk_level, risk_score = _risk_level(spam_probability, heuristics)

    return PredictionResult(
        label="spam" if spam_probability >= 0.5 else "ham",
        is_spam=spam_probability >= 0.5,
        spam_probability=spam_probability,
        ham_probability=ham_probability,
        confidence=max(spam_probability, ham_probability),
        risk_level=risk_level,
        risk_score=risk_score,
        ml_signals={
            "algorithm": "LogisticRegression",
            "vectorizer": "TF-IDF (1-2 ngrams)",
            "decision_threshold": 0.5,
        },
        heuristic_signals=heuristics,
        processing_ms=elapsed_ms,
        pipeline="spam_pipeline.joblib",
    )


def summarize_importances(top_k: int = 15) -> dict:
    """Return the most influential tokens per class for the Model Intelligence page."""
    pipeline = load_pipeline(_default_model_path())
    vectorizer = pipeline.named_steps["vectorizer"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    order = coefs.argsort()
    spam_top = [(feature_names[i], float(coefs[i])) for i in order[-top_k:][::-1]]
    ham_top = [(feature_names[i], float(coefs[i])) for i in order[:top_k]]
    return {"spam_indicators": spam_top, "ham_indicators": ham_top[::-1]}


def _default_model_path() -> str:
    from app.config import config
    return str(config.model_path)