"""Server-rendered pages."""
from __future__ import annotations

import json

from flask import Blueprint, current_app, render_template, request

from app.config import config
from ml import predictor
from services import history


web = Blueprint("web", __name__)


@web.get("/")
def landing():
    metrics = _load_metrics()
    stats = history.compute_stats()
    return render_template(
        "landing.html",
        metrics=metrics,
        stats=stats,
        max_input_chars=config.max_input_chars,
    )


@web.get("/analyzer")
def analyzer():
    return render_template(
        "analyzer.html",
        max_input_chars=config.max_input_chars,
        result=None,
        form={"subject": "", "sender": "", "body": ""},
    )


@web.post("/analyzer")
def analyzer_submit():
    subject = (request.form.get("subject") or "").strip()
    sender = (request.form.get("sender") or "").strip()
    body = (request.form.get("body") or "").strip()
    total = len(subject) + len(sender) + len(body)
    error = None
    result = None
    if total == 0:
        error = "Provide at least one of subject, sender, or body."
    elif total > config.max_input_chars:
        error = f"Input exceeds the {config.max_input_chars} character limit."
    else:
        try:
            prediction = predictor.predict_email(
                subject, sender, body, str(config.model_path)
            )
        except FileNotFoundError as exc:
            error = str(exc)
        except ValueError as exc:
            error = str(exc)
        else:
            history.record_prediction(
                subject=subject,
                sender=sender,
                body=body,
                label=prediction.label,
                confidence=prediction.confidence,
                spam_probability=prediction.spam_probability,
                risk_level=prediction.risk_level,
                risk_score=prediction.risk_score,
                processing_ms=prediction.processing_ms,
            )
            result = prediction.as_dict()

    return render_template(
        "analyzer.html",
        max_input_chars=config.max_input_chars,
        result=result,
        error=error,
        form={"subject": subject, "sender": sender, "body": body},
    )


@web.get("/dashboard")
def dashboard():
    metrics = _load_metrics()
    stats = history.compute_stats()
    return render_template("dashboard.html", metrics=metrics, stats=stats)


@web.get("/history")
def history_page():
    rows = history.list_predictions(limit=100)
    return render_template("history.html", rows=rows)


@web.get("/model")
def model_page():
    metrics = _load_metrics()
    try:
        importances = predictor.summarize_importances()
    except FileNotFoundError as exc:
        return render_template(
            "model.html",
            metrics=metrics,
            importances=None,
            error=str(exc),
        )
    return render_template("model.html", metrics=metrics, importances=importances)


def _load_metrics() -> dict:
    if not config.metrics_path.exists():
        return {}
    try:
        return json.loads(config.metrics_path.read_text())
    except json.JSONDecodeError:
        current_app.logger.warning("metrics.json is not valid JSON")
        return {}