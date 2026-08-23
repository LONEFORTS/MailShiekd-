"""MailShield model training pipeline.

Builds a reproducible TF-IDF + Logistic Regression pipeline on the SMS Spam
Collection dataset and persists the fitted pipeline together with evaluation
metrics that the application surfaces on the Model Intelligence page.
"""
from __future__ import annotations

import json
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


SMS_SPAM_ZIP_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _fetch_sms_corpus() -> pd.DataFrame:
    """Download and parse the SMS Spam Collection corpus (UCI).

    Returns a DataFrame with columns ``label`` (``ham``/``spam``) and ``text``.
    """
    archive_path = DATA_DIR / "smsspamcollection.zip"
    if not archive_path.exists():
        import urllib.request

        try:
            urllib.request.urlretrieve(SMS_SPAM_ZIP_URL, archive_path)
        except Exception as exc:  # pragma: no cover - network failures
            raise RuntimeError(
                "Unable to download the SMS Spam Collection dataset. "
                "Run training with --local to use the bundled fallback corpus."
            ) from exc

    extract_dir = DATA_DIR / "smsspamcollection"
    if not extract_dir.exists():
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(extract_dir)

    data_file = extract_dir / "SMSSpamCollection"
    if not data_file.exists():
        # Some archives nest one level deeper.
        candidates = list(extract_dir.rglob("SMSSpamCollection"))
        if not candidates:
            raise FileNotFoundError("SMSSpamCollection not found in archive")
        data_file = candidates[0]

    rows = []
    for line in data_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        label, text = line.split("\t", 1)
        rows.append({"label": label.strip().lower(), "text": text.strip()})
    return pd.DataFrame(rows)


def _load_fallback_corpus() -> pd.DataFrame:
    """A small but realistic corpus used if the SMS dataset cannot be fetched."""
    spam = [
        "WINNER!! As a valued network customer you have been selected to receive a $1000 prize. Call 09061701461 to claim.",
        "Free entry in our weekly draw! Text WIN to 88123 now.",
        "URGENT! Your mobile number has won 2000 pounds. Call 09058094455 to collect.",
        "SIX chances to win CASH! From 100 to 20,000 pounds. Text 'YES' to 86688.",
        "Get a FREE ringtone, just reply YES now to this message!",
        "Congratulations! You've been selected for a free cruise. Call 0800456789 NOW.",
        "WIN $5000 shopping spree! Reply STOP to opt out, otherwise text CLAIM to 88123.",
        "Cheap Viagra, Cialis online! 70% off. Order today at example-pharmacy.tld.",
        "You have won a free holiday to Bahamas! Call 09050001888 to claim your prize.",
        "URGENT: Your account has been compromised. Click http://bit.ly/secure-login to verify.",
        "Limited offer! 90% discount on luxury watches. Buy now at amazing-deals.tld.",
        "Earn $5000/week from home! No experience needed. Apply at easy-money.tld.",
        "Claim your tax refund of $1234. Visit http://gov-refund.example to submit details.",
        "Hot singles in your area want to meet you! Click http://meet-local.tld now.",
        "Exclusive deal: Rolex watches for $99. Visit luxury-deals.example today!",
        "Your PayPal account has been limited. Verify at http://paypa1-secure.example/login",
        "CONGRATULATIONS! You won a $500 Walmart gift card. Claim at walmart-rewards.example",
        "Make money fast with this one weird trick! Visit cash-fast.example now!",
        "Bank alert: Unusual activity detected. Confirm identity at secure-bank.example",
        "Free iPhone 15! You've been chosen as our lucky winner. Click http://free-gift.tld",
    ]
    ham = [
        "Hey, are we still on for lunch tomorrow at 1pm?",
        "Don't forget to pick up milk and eggs on your way home.",
        "Can you send me the notes from yesterday's meeting?",
        "Meeting has been moved to Thursday at 3pm in conference room B.",
        "Happy birthday! Hope you have an amazing day with family and friends.",
        "The report you asked for is attached. Let me know if you need changes.",
        "Are you coming to the team dinner on Friday? Please confirm by Wednesday.",
        "Library book is due next Monday. I will drop it off tomorrow morning.",
        "Quick reminder to submit your timesheet before end of day Friday.",
        "Thanks for the help earlier, really appreciate it! Talk soon.",
        "Flight has been delayed by 2 hours. Will arrive around 9pm instead.",
        "Reminder: dentist appointment on Tuesday at 4pm, please be on time.",
        "Can we reschedule our call to next week? Something came up at work.",
        "Just got home, the trip was great. Will share photos when I unpack.",
        "Please review the attached contract and let me know your thoughts.",
        "Coffee at 10? I will be at the usual place near the office.",
        "Project deadline extended to next Friday. Use the extra time wisely.",
        "Kids have soccer practice at 5pm, can you pick them up after?",
        "Lunch was delicious, thanks for the recommendation of that new place.",
        "Will call you later tonight, in a meeting right now. About an hour.",
    ]
    return pd.DataFrame(
        {"label": ["spam"] * len(spam) + ["ham"] * len(ham),
         "text": spam + ham}
    )


def load_corpus(use_local: bool = False) -> pd.DataFrame:
    """Load the SMS spam corpus or the bundled fallback."""
    if use_local:
        return _load_fallback_corpus()
    try:
        return _fetch_sms_corpus()
    except Exception as exc:  # pragma: no cover
        print(f"[train] Falling back to local corpus: {exc}", file=sys.stderr)
        return _load_fallback_corpus()


def build_pipeline() -> Pipeline:
    """Construct the TF-IDF + Logistic Regression pipeline."""
    vectorizer = TfidfVectorizer(
        lowercase=True,
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        strip_accents="unicode",
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z']+\b",
    )
    classifier = LogisticRegression(
        solver="liblinear",
        C=1.0,
        max_iter=1000,
        random_state=42,
    )
    return Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", classifier),
    ])


def evaluate(pipeline: Pipeline, X_test: pd.Series, y_test: pd.Series) -> dict:
    """Compute evaluation metrics for the trained pipeline."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label="spam")),
        "recall": float(recall_score(y_test, y_pred, pos_label="spam")),
        "f1": float(f1_score(y_test, y_pred, pos_label="spam")),
        "confusion_matrix": {
            "labels": ["ham", "spam"],
            "matrix": cm.tolist(),
        },
        "classification_report": classification_report(
            y_test, y_pred, labels=["ham", "spam"], output_dict=True
        ),
        "test_size": int(len(y_test)),
        "spam_probability_stats": {
            "min": float(np.min(y_proba[:, 1])),
            "max": float(np.max(y_proba[:, 1])),
            "mean": float(np.mean(y_proba[:, 1])),
            "median": float(np.median(y_proba[:, 1])),
        },
    }


def extract_top_features(pipeline: Pipeline, top_k: int = 30) -> dict:
    """Return the most influential spam/ham tokens by linear coefficients."""
    vectorizer: TfidfVectorizer = pipeline.named_steps["vectorizer"]
    classifier: LogisticRegression = pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    order = np.argsort(coefs)
    ham_top = [(feature_names[i], float(coefs[i])) for i in order[:top_k]]
    spam_top = [(feature_names[i], float(coefs[i])) for i in order[-top_k:][::-1]]
    return {"spam_indicators": spam_top, "ham_indicators": list(reversed(ham_top))}


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    use_local = "--local" in argv

    print("[train] Loading corpus...")
    df = load_corpus(use_local=use_local)
    print(f"[train] Loaded {len(df)} messages ({df['label'].value_counts().to_dict()})")

    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    print("[train] Fitting pipeline...")
    pipeline.fit(X_train, y_train)

    print("[train] Evaluating on hold-out set...")
    metrics = evaluate(pipeline, X_test, y_test)
    metrics["feature_importance"] = extract_top_features(pipeline)
    metrics["training_corpus"] = {
        "source": "local-fallback" if use_local else "sms-spam-collection-uci",
        "total_messages": int(len(df)),
        "train_messages": int(len(X_train)),
        "test_messages": int(len(X_test)),
        "class_balance": df["label"].value_counts().to_dict(),
    }
    metrics["model"] = {
        "algorithm": "LogisticRegression",
        "vectorizer": "TF-IDF (1-2 ngrams, sublinear_tf)",
        "solver": "liblinear",
        "regularization": "L2, C=1.0",
    }

    model_path = MODELS_DIR / "spam_pipeline.joblib"
    metrics_path = MODELS_DIR / "metrics.json"

    joblib.dump(pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"[train] Pipeline saved to {model_path}")
    print(f"[train] Metrics saved to {metrics_path}")
    print(f"[train] Accuracy: {metrics['accuracy']:.4f}  "
          f"Precision: {metrics['precision']:.4f}  "
          f"Recall: {metrics['recall']:.4f}  "
          f"F1: {metrics['f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())