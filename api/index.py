"""Optional Vercel serverless entrypoint.

Vercel's serverless runtime is read-only except for /tmp, so persistent
SQLite history is NOT supported in this mode. Only inference is exposed.

Local development still uses ``wsgi.py``.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Move the SQLite file into /tmp so writes do not fail under Vercel.
os.environ.setdefault("DATABASE_URL", "sqlite:///" + tempfile.gettempdir() + "/mailshield-vercel.db")
os.environ.setdefault("FLASK_ENV", "production")
os.environ.setdefault("SECRET_KEY", "vercel-runtime")

from app import create_app  # noqa: E402

app = create_app()


def handler(request, response):  # pragma: no cover - Vercel runtime
    """Adapt the WSGI app to Vercel's legacy handler signature if needed."""
    from io import BytesIO

    body = request.body if isinstance(request.body, (bytes, bytearray)) else (request.body or b"")
    environ = {
        "REQUEST_METHOD": request.method,
        "PATH_INFO": request.path,
        "QUERY_STRING": request.query_string if hasattr(request, "query_string") else "",
        "SERVER_NAME": request.host.split(":")[0] if hasattr(request, "host") else "",
        "SERVER_PORT": request.host.split(":")[1] if hasattr(request, "host") and ":" in request.host else "80",
        "SERVER_PROTOCOL": "HTTP/1.1",
        "wsgi.url_scheme": "https" if request.headers.get("x-forwarded-proto", "https") == "https" else "http",
        "wsgi.input": BytesIO(body),
        "wsgi.errors": sys.stderr,
        "wsgi.multithread": False,
        "wsgi.multiprocess": False,
        "wsgi.run_once": True,
        "CONTENT_TYPE": request.headers.get("content-type", ""),
        "CONTENT_LENGTH": str(len(body)),
    }
    for key, value in request.headers.items():
        environ["HTTP_" + key.upper().replace("-", "_")] = value

    captured = {"status": 200, "headers": []}

    def start_response(status, headers, exc_info=None):
        captured["status"] = int(status.split(" ", 1)[0])
        captured["headers"] = headers
        return response

    chunks = app.wsgi_app(environ, start_response)
    payload = b"".join(chunks)
    for header, value in captured["headers"]:
        response.set_header(header, value)
    response.status_code = captured["status"]
    response.send(payload)
    return response