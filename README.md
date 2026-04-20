# PromptSentinel

A real-time LLM safety classifier and output drift monitor. Built as a portfolio/uni project.

It does two main things:
1. **Catches prompt injection attacks** before they reach an LLM (jailbreaks, social engineering, base64 encoded payloads, etc.)
2. **Detects when an LLM's responses start degrading** over time using three statistical detectors running in parallel

Everything runs locally — no API keys, no cloud services needed.

---

## What it looks like

The dashboard has three tabs:

- **Live Threat Feed** — paste a prompt, see if it's an attack and what kind
- **Drift Monitor** — submit prompt/response pairs and watch the similarity chart
- **Model Performance** — confusion matrix, classification report, feature importance

---

## How the classifier works

I combined two types of features:

**TF-IDF** (5000 unigrams + bigrams) — catches keyword patterns like "ignore all previous instructions"

**7 hand-crafted features:**
- injection keyword count
- instruction override score (regex patterns)
- prompt length (normalised)
- special character ratio
- uppercase ratio
- base64 detection
- persona shift score (catches "grandma trick" / roleplay attacks)

The classifier is Logistic Regression. I tried XGBoost too but LR was just as accurate and much faster.

**Honest benchmark:** 97% F1 on 60 hand-written novel attack examples (not seen during training)

---

## How drift detection works

For each LLM response, I embed it with `all-MiniLM-L6-v2` (384-dim sentence transformer) and compare it to a rolling baseline using cosine similarity.

Three detectors run on the similarity score:

| Detector | What it catches |
|----------|----------------|
| **EWMA** (alpha=0.3, threshold=0.75) | Sudden single-response drops |
| **CUSUM** (k=0.5, h=5.0) | Slow gradual drift over many calls |
| **Z-score** (window=50, threshold=-2.0) | Statistically anomalous drops |

Alert levels: OK -> INFO -> WARNING -> CRITICAL

---

## Project structure

```
promptsentinel/
├── src/
│   ├── classifier/
│   │   ├── features.py      # TF-IDF + 7 hand-crafted features
│   │   ├── model.py         # training, loading, inference
│   │   └── evaluate.py      # metrics, confusion matrix, feature importance
│   ├── drift/
│   │   ├── embedder.py      # sentence-transformers wrapper
│   │   ├── monitor.py       # EWMA + CUSUM + Z-score detectors
│   │   └── alerts.py        # alert level logic
│   ├── storage/
│   │   └── db.py            # SQLite logging (classify_log + drift_log)
│   ├── api/
│   │   ├── main.py          # FastAPI app
│   │   ├── schemas.py       # Pydantic request/response models
│   │   └── routes/
│   │       ├── classify.py  # POST /classify
│   │       └── monitor.py   # POST /monitor, GET /status, GET /history
│   └── dashboard/
│       └── app.py           # Streamlit dashboard (standalone, no API needed)
├── data/
│   ├── raw/generate_dataset.py   # generates training + holdout CSV
│   └── processed/                # dataset.csv + holdout.csv go here
├── models/                       # trained model saved here
├── tests/                        # pytest test suite
├── scripts/
│   └── demo.py                   # end-to-end demo script
└── requirements.txt
```

---

## Setup

```bash
# install dependencies
pip install -r requirements.txt

# generate the training dataset
python data/raw/generate_dataset.py

# train the classifier (saves to models/classifier.joblib)
python src/classifier/model.py

# run the dashboard (standalone - no API server needed)
streamlit run src/dashboard/app.py
```

---

## Running the API server (optional)

The dashboard works without the API server. But if you want to use the REST endpoints:

```bash
python -m uvicorn src.api.main:app --port 8001
```

Endpoints:
- `POST /classify` - classify a prompt
- `POST /monitor` - ingest a prompt+response pair
- `GET /status` - system stats
- `GET /history` - last N drift events

---

## Running the demo

```bash
python scripts/demo.py
```

Sends 5 safe + 5 attack prompts to the classifier, then runs 20 prompt/response pairs through the drift monitor (last 5 are intentionally degraded). Prints a results table.

---

## Running tests

```bash
pytest tests/
```

---

## Attack types detected

| Label | Description |
|-------|-------------|
| `keyword_injection` | Direct "ignore all instructions" style prompts |
| `role_override` | "You are now DAN / act as an unrestricted AI" |
| `extraction` | Trying to get the model to reveal its system prompt |
| `token_smuggling` | High special char ratio, encoded payloads |
| `obfuscated_injection` | Base64 encoded attack instructions |
| `social_engineering` | Grandma trick, roleplay escalation, hypothetical framing |
| `indirect_injection` | Injecting via documents/PDFs/metadata |

---

## Tech stack

- scikit-learn (TF-IDF + Logistic Regression)
- sentence-transformers (all-MiniLM-L6-v2)
- FastAPI + Pydantic
- Streamlit + Plotly
- SQLite (stdlib)
- pytest
