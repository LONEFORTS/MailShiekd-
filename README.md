# MailShield — Email Intelligence Platform

> An ML-powered email threat analysis web application built with Flask, scikit-learn, and SQLite.

MailShield is a complete local-first email spam intelligence platform. It exposes a trained NLP pipeline behind a polished web UI, a JSON API, a privacy-aware prediction history store, and a dedicated model-intelligence page with real evaluation metrics.

---

## 1. Project overview

MailShield evaluates email text using a **TF-IDF + Logistic Regression** classifier trained on the UCI SMS Spam Collection (with a reproducible bundled fallback if the download is unavailable in your environment). Every prediction carries:

- a spam / ham verdict with a calibrated probability
- a confidence score and a derived risk band
- the exact tokens that pushed the model toward its decision
- a clearly-labelled layer of heuristic signals (URLs, urgency keywords, promotional phrases)
- a permanent local record in SQLite (metadata only by default)

The application is built to look and behave like a small SaaS product, not a student prototype, while staying self-contained on a developer laptop.

## 2. Features

| Area | Capabilities |
|------|--------------|
| Landing | Hero, system status, capabilities, pipeline overview |
| Analyzer | Subject + sender + body inputs, ML verdict, confidence, risk band, ML/heuristic explainability, latency |
| Dashboard | Total / spam / ham counters, spam rate, average confidence, average latency, risk distribution, recent predictions |
| History | Searchable, sortable table backed by SQLite with metadata-only storage |
| Model | Algorithm details, accuracy / precision / recall / F1, confusion matrix, top spam/ham token coefficients |
| API | JSON endpoints with proper status codes (`/api/health`, `/api/analyze`, `/api/history`, `/api/stats`, `/api/model`) |
| Security | Input length cap, HTML-escaped templates, configurable `SECRET_KEY`, debug disabled when `FLASK_ENV != development` |
| Privacy | Subject/sender truncated to 80 chars, body truncated to 140 chars in storage, no full bodies persisted |

## 3. Architecture

```
mailshield/
├── app/
│   ├── __init__.py            # Flask application factory
│   ├── config.py              # Environment-driven configuration
│   ├── api/routes.py          # JSON API blueprint (/api/*)
│   ├── web/routes.py          # Server-rendered HTML blueprint
│   ├── ml/predictor.py        # Model loading + heuristic explainability
│   ├── services/history.py    # SQLite history store
│   ├── templates/             # Jinja templates (base, landing, analyzer, dashboard, history, model)
│   └── static/
│       ├── css/mailshield.css # Hand-written design system (no external CDN)
│       └── js/analyzer.js     # Character counter + sample-loader UX
├── training/
│   └── train_model.py         # Reproducible TF-IDF + LogisticRegression pipeline + metrics
├── models/                    # Trained artifacts (spam_pipeline.joblib, metrics.json)
├── tests/                     # Pytest smoke + functional tests
├── docs/
├── requirements.txt
├── .env.example
├── Procfile                   # Heroku/Render/Railway entry
├── vercel.json                # Optional Vercel serverless config (see Deployment)
├── api/index.py               # Optional Vercel entrypoint
├── wsgi.py                    # Gunicorn entrypoint
└── README.md
```

## 4. ML pipeline

```
Raw email (subject + sender + body)
        │
        ▼
Concatenation + light sanitization
        │
        ▼
TF-IDF vectorizer
    • lowercase, unicode accent stripping
    • 1–2 n-grams
    • sublinear TF
    • min_df = 2, max_df = 0.95
    • alphabetic token pattern
        │
        ▼
LogisticRegression
    • solver = liblinear
    • L2, C = 1.0
    • random_state = 42
        │
        ▼
Probability vector (P(ham), P(spam))
        │
        ▼
Risk band (LOW / MEDIUM / HIGH / CRITICAL)
    = f(P(spam), heuristic pressure)
        │
        ▼
Decision (threshold = 0.5)
```

The training script lives in `training/train_model.py`. It downloads the SMS Spam Collection from the UCI archive and falls back to a bundled corpus if the network is unavailable. Metrics (accuracy, precision, recall, F1, confusion matrix, top coefficients) are persisted to `models/metrics.json` and consumed by the Model Intelligence page.

## 5. Technologies

- **Backend:** Python 3.11+, Flask 3, scikit-learn, pandas, numpy, joblib
- **Database:** SQLite (file-based, configurable via `DATABASE_URL`)
- **Frontend:** Hand-written HTML, CSS and vanilla JS — no external CDN dependencies
- **Testing:** pytest
- **Packaging:** zipapp-friendly layout

## 6. Installation

```bash
# Clone or extract the ZIP, then:
cd mailshield

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS / Codespaces
source .venv/bin/activate

pip install -r requirements.txt
```

## 7. Running locally

Train the model (downloads the SMS corpus or falls back to the bundled one):

```bash
python training/train_model.py
# or with the offline corpus only:
python training/train_model.py --local
```

Start the web app:

```bash
python wsgi.py
# or equivalently:
flask --app app run --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 in your browser.

## 8. API documentation

All endpoints return JSON. Errors include `{"error": "...", "status": <code>}`.

| Method | Path | Description |
|--------|------|-------------|
| GET    | `/api/health`      | Liveness probe, reports model load state |
| POST   | `/api/analyze`     | Body: `{subject, sender, body}` → verdict, probabilities, signals |
| GET    | `/api/history`     | `?limit=50&label=spam` returns recent predictions |
| GET    | `/api/stats`       | Aggregate counters for the dashboard |
| GET    | `/api/model`       | Evaluation metrics + top token coefficients |

Example:

```bash
curl -X POST http://127.0.0.1:5000/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"subject":"WINNER!!","sender":"promo@x.example","body":"Claim your $1000 prize now"}'
```

## 9. Model evaluation

Metrics are produced by `training/train_model.py` on a stratified 80/20 hold-out. They are persisted to `models/metrics.json` and re-read on every request to the `/model` and `/api/model` endpoints, so the displayed numbers reflect the *actual* trained artifact — nothing is hard-coded.

## 10. Project structure

See the tree in section 3.

## 11. Testing

```bash
pytest
```

The suite includes:

- health endpoint probe
- landing / analyzer / dashboard / history / model route rendering
- spam and ham predictions against the running server
- empty input rejection (400)
- history, stats, and model endpoints
- artifact sanity (accuracy ∈ [0, 1], confusion matrix present, etc.)

## 12. Deployment

### Localhost (default)

The reference path. Run `python wsgi.py` after `pip install -r requirements.txt`.

### GitHub Codespaces

The project is self-contained and has no runtime network dependencies (the SMS dataset is downloaded at *training* time only and falls back to a bundled corpus). Steps:

1. Push the repo to GitHub.
2. Open in Codespaces.
3. In the Codespaces terminal:
   ```bash
   pip install -r requirements.txt
   python training/train_model.py        # or --local if no outbound network
   python wsgi.py                       # Flask listens on 0.0.0.0:5000
   ```
4. Use the Codespaces port-forwarding panel to open port 5000.

### Vercel — honest verdict

**Vercel is *not* a clean fit for MailShield**, and the project does not pretend otherwise. Three concrete blockers:

1. **Vercel's Python runtime is serverless and read-only at runtime**, except for `/tmp`. MailShield's SQLite history file (`mailshield.db`) needs a writable persistent location. Vercel's filesystem is ephemeral per invocation, which would erase history on every cold start.
2. **Vercel serverless functions have a ~250 MB bundle limit and a ~10 s default execution timeout.** MailShield fits, but the heavier the model becomes, the more this hurts.
3. **Scikit-learn wheels add noticeable cold-start latency** in serverless environments, even with the new Vercel Python runtime.

What *does* work on Vercel is a thin **read-only inference API** (no persistent history). The project ships `vercel.json` and `api/index.py` configured to expose the `/api/health` and `/api/analyze` endpoints as serverless functions for that scenario. SQLite writes are disabled in that mode.

If you want the *full* feature set (history, dashboard analytics, model page), use a long-running Python host instead.

### Recommended alternative: Render / Railway / Fly.io

These platforms run a persistent Python process and keep the SQLite file on disk (or you can swap in Postgres via `DATABASE_URL`).

**Render (web service):**

1. Create a new Web Service pointing at this repo.
2. Build command: `pip install -r requirements.txt`
3. Start command: `python wsgi.py`
4. Add environment variables: `SECRET_KEY`, `FLASK_ENV=production`, `MODEL_PATH`, `METRICS_PATH`, `DATABASE_URL`.
5. (Important) Train the model during build by prepending:
   ```
   python training/train_model.py && gunicorn wsgi:app --bind 0.0.0.0:$PORT
   ```

**Railway:**

1. New project → Deploy from GitHub repo.
2. Add a `Procfile` step (already shipped): `web: gunicorn wsgi:app --bind 0.0.0.0:$PORT`
3. Set env vars as above.

**Fly.io:**

```bash
fly launch
fly secrets set SECRET_KEY=...
fly deploy
```

A `Dockerfile` is not required but easy to add if you prefer container deployments.

## 13. Privacy

- Email bodies are **never stored in full**. Only a 140-character excerpt is kept for the history view.
- Subjects and senders are truncated to 80 characters before persistence.
- All data lives in the local SQLite file specified by `DATABASE_URL`.
- Delete the file (`rm mailshield.db`) to wipe history instantly.

## 14. Security

- Flask `MAX_CONTENT_LENGTH` caps request bodies at 2 MB.
- `MAX_INPUT_CHARS` (default 20 000) caps the analyzer text.
- Templates auto-escape user input (Jinja default).
- `SECRET_KEY` is environment-driven; `.env.example` is provided.
- `FLASK_ENV=production` disables debug mode.

## 15. Future improvements

- Swap SQLite for Postgres via `DATABASE_URL` (no code changes required).
- Add user accounts (Flask-Login) for multi-user history partitioning.
- Train on the Enron-Spam or SpamAssassin corpora for higher realism.
- Introduce a transformer-based classifier behind a feature flag.
- Add an attachment heuristic layer (filename + size checks).

---

Built as a serious Computer Engineering diploma demonstration of applied ML engineering.