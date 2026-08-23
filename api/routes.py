"""JSON API blueprint."""
from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from app.config import config
from ml import predictor
from services import history


api = Blueprint("api", __name__, url_prefix="/api")


def _error(message: str, status: int):
    return jsonify({"error": message, "status": status}), status


@api.get("/health")
def health():
    try:
        predictor.load_pipeline(str(config.model_path))
        model_ok = True
    except Exception as exc:
        model_ok = False
        current_app.logger.warning("Model not loaded: %s", exc)
    return jsonify({
        "status": "ok" if model_ok else "degraded",
        "model_loaded": model_ok,
        "max_input_chars": config.max_input_chars,
    })


@api.post("/analyze")
def analyze():
    payload = request.get_json(silent=True) or {}
    subject = (payload.get("subject") or "").strip()
    sender = (payload.get("sender") or "").strip()
    body = (payload.get("body") or "").strip()
    text_length = len(subject) + len(sender) + len(body)
    if text_length == 0:
        return _error("Provide at least one of subject, sender, or body.", 400)
    if text_length > config.max_input_chars:
        return _error(
            f"Input exceeds the {config.max_input_chars} character limit.", 413
        )

    try:
        result = predictor.predict_email(subject, sender, body, str(config.model_path))
    except FileNotFoundError as exc:
        return _error(str(exc), 503)
    except ValueError as exc:
        return _error(str(exc), 400)

    record_id = history.record_prediction(
        subject=subject,
        sender=sender,
        body=body,
        label=result.label,
        confidence=result.confidence,
        spam_probability=result.spam_probability,
        risk_level=result.risk_level,
        risk_score=result.risk_score,
        processing_ms=result.processing_ms,
    )
    response = result.as_dict()
    response["id"] = record_id
    return jsonify(response), 200


@api.get("/history")
def history_endpoint():
    limit = int(request.args.get("limit", 50))
    label = request.args.get("label")
    if label and label not in {"spam", "ham"}:
        return _error("label must be 'spam' or 'ham'", 400)
    rows = history.list_predictions(limit=limit, label=label)
    return jsonify({"count": len(rows), "results": rows}), 200


@api.get("/stats")
def stats():
    return jsonify(history.compute_stats()), 200


@api.get("/model")
def model_info():
    metrics_path = config.metrics_path
    if metrics_path.exists():
        import json
        metrics = json.loads(metrics_path.read_text())
    else:
        metrics = {}
    try:
        importances = predictor.summarize_importances()
    except FileNotFoundError as exc:
        return _error(str(exc), 503)
    return jsonify({"metrics": metrics, "importances": importances}), 200