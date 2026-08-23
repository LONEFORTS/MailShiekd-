"""Application factory."""
from __future__ import annotations

import logging

from flask import Flask

from api.routes import api as api_blueprint
from app.config import config
from services import history
from web.routes import web as web_blueprint


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.update(
        SECRET_KEY=config.secret_key,
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,
        JSON_SORT_KEYS=False,
    )

    logging.basicConfig(level=logging.INFO)

    app.register_blueprint(web_blueprint)
    app.register_blueprint(api_blueprint)

    try:
        history.init_db()
    except Exception as exc:  # pragma: no cover - defensive logging
        app.logger.warning("Could not initialize database: %s", exc)

    return app


app = create_app()