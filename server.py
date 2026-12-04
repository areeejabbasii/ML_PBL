"""
PhishGuard AI - FastAPI backend

Replaces the Streamlit front end. All ML logic still lives in src/ (unchanged):
    src/shap_explanations.py  -> PhishGuardExplainer
    src/domain_reputation.py  -> optional VirusTotal lookup

Run from the project root (the folder that contains models/ and src/):
    python -m uvicorn server:app --reload --port 8000
Then open http://localhost:8000  (interactive API docs: /docs)
"""

import csv
import io
import json
import math
import sqlite3
import sys
import threading
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from shap_explanations import PhishGuardExplainer  # noqa: E402
from domain_reputation import ReputationLookupError, lookup_virustotal_domain  # noqa: E402
from sensitivity import CONFIDENCE_BANDS, analyze_feature_sensitivity  # noqa: E402

DB_PATH = ROOT / "phishguard_history.db"
CONFIG_PATH = ROOT / "models" / "improved" / "training_config_improved.json"
RELIABILITY_PATH = ROOT / "reports" / "reliability_by_confidence.csv"
RELIABILITY_DETAIL_PATH = ROOT / "reports" / "reliability_detail.csv"
WEB_DIR = ROOT / "web"
MAX_URL_LENGTH = 2048
MAX_BULK_ROWS = 300

MODEL_CHOICES = {
    "random_forest": "Random Forest (best F1, lowest false positives)",
    "xgboost": "XGBoost (lowest false negatives)",
    "logistic_regression": "Logistic Regression (fast linear baseline)",
}

# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
_explainers: dict = {}
_explainer_lock = threading.Lock()  # SHAP explainers are not guaranteed thread-safe


def get_explainer(slug: str) -> PhishGuardExplainer:
    if slug not in MODEL_CHOICES:
        raise HTTPException(status_code=400, detail=f"Unknown model '{slug}'.")
    with _explainer_lock:
        if slug not in _explainers:
            _explainers[slug] = PhishGuardExplainer(model_type=slug)
        return _explainers[slug]


def _warm_up():
    try:
        get_explainer("random_forest")
    except Exception as exc:  # the first request will surface a proper error
        print(f"[warm-up] could not preload model: {exc}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="PhishGuard AI", version="2.0", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def jsonable(obj):
    """Convert numpy types / NaN so FastAPI can serialise the explainer output."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return jsonable(obj.item())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def risk_tier(p_phish: float, threshold: float, is_uncertain: bool) -> dict:
    """Same tiers as the original Streamlit app."""
    if is_uncertain:
        return {"level": "moderate", "label": "Moderate / uncertain risk"}
    if p_phish >= 0.75:
        return {"level": "critical", "label": "Critical risk"}
    if p_phish >= threshold:
        return {"level": "high", "label": "High risk"}
    if p_phish >= 0.25:
        return {"level": "moderate", "label": "Moderate / uncertain risk"}
    return {"level": "low", "label": "Low risk"}


def run_reputation(hostname: str) -> dict:
    try:
        return jsonable(lookup_virustotal_domain(hostname))
    except ReputationLookupError as error:
        return {"status": "error", "message": str(error)}
    except Exception as error:  # never let an optional lookup break a scan
        return {"status": "error", "message": str(error)}


def analyse(url: str, model: str, check_reputation: bool, top_features: int = 12) -> dict:
    explainer = get_explainer(model)
    with _explainer_lock:
        result = explainer.explain_prediction(url, top_features=top_features)
    result = jsonable(result)

    reputation = None
    if check_reputation:
        hostname = (result.get("diagnostics") or {}).get("hostname", "")
        reputation = run_reputation(hostname)

    p_phish = float(result["probability_phishing"])
    p_legit = float(result["probability_legitimate"])
    threshold = float(result["threshold"])
    flagged = bool(reputation) and reputation.get("status") == "flagged"
    is_uncertain = bool(result.get("is_uncertain")) and not flagged
    label = "PHISHING" if flagged else result["prediction_label"]

    if flagged:
        risk = {"level": "critical", "label": "External reputation alert"}
    else:
        risk = risk_tier(p_phish, threshold, is_uncertain)

    # Verdict + plain-language copy (same decision tree as the old app)
    if label == "PHISHING":
        verdict = "phishing"
        headline = "Likely phishing"
        lead = ("VirusTotal reported detections for this domain. "
                if flagged else "The URL model found risk patterns. ")
        message = lead + "Do not trust this link or enter credentials without independent verification."
    elif result["prediction_label"] == "UNCERTAIN":
        verdict = "uncertain"
        headline = "Uncertain: verify before trusting"
        message = ("The model score and the independent URL structure checks disagree. "
                   "This is not a safe verdict. Confirm the domain through a trusted source.")
    elif is_uncertain or p_phish >= 0.25:
        verdict = "borderline"
        headline = "Borderline: treat with caution"
        message = (f"The model leans legitimate ({p_legit * 100:.2f}%), but confidence is borderline "
                   "or the signals are mixed. Verify the source independently.")
    else:
        verdict = "legitimate"
        headline = "Looks legitimate (not a guarantee)"
        message = ("No strong phishing patterns were found in the URL text. Automated analysis cannot "
                   "prove a site is safe, so still check the domain and the sender.")

    features = result.get("features") or {}
    scope_note = features.get("has_nonempty_path", 0) == 1 or features.get("is_https", 0) == 0

    response = {
        "url": result["url"],
        "model": model,
        "verdict": verdict,
        "headline": headline,
        "message": message,
        "risk": risk,
        "probability_phishing": p_phish,
        "probability_legitimate": p_legit,
        "confidence": float(result.get("confidence", max(p_phish, p_legit))),
        "threshold": threshold,
        "is_uncertain": is_uncertain,
        "scope_note": bool(scope_note),
        "reputation": reputation,
        "explanation_summary": result.get("explanation_summary", ""),
        "phishing_indicators": result.get("phishing_indicators", []),
        "legitimate_indicators": result.get("legitimate_indicators", []),
        "top_features": result.get("top_features", []),
        "has_shap": bool(result.get("has_shap")),
        "diagnostics": result.get("diagnostics", {}),
        "features": features,
    }
    return response


# --------------------------------------------------------------------------- #
# History (SQLite)
# --------------------------------------------------------------------------- #
def init_db():
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS scans (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   url TEXT NOT NULL,
                   model TEXT NOT NULL,
                   verdict TEXT NOT NULL,
                   risk_label TEXT NOT NULL,
                   p_phish REAL NOT NULL,
                   created_at TEXT NOT NULL
               )"""
        )
        db.commit()


def save_scan(r: dict) -> dict:
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(sqlite3.connect(DB_PATH)) as db:
        cur = db.execute(
            "INSERT INTO scans (url, model, verdict, risk_label, p_phish, created_at) VALUES (?,?,?,?,?,?)",
            (r["url"], r["model"], r["verdict"], r["risk"]["label"], r["probability_phishing"], created),
        )
        db.commit()
        return {"id": cur.lastrowid, "scanned_at": created}


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
class ScanRequest(BaseModel):
    url: str
    model: str = "random_forest"
    check_reputation: bool = False


class SensitivityRequest(BaseModel):
    url: str
    model: str = "random_forest"

    class Config:
        extra = "forbid"


@app.post("/api/scan")
def scan(req: ScanRequest):
    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=422, detail="Enter a URL to analyze.")
    if len(url) > MAX_URL_LENGTH:
        raise HTTPException(status_code=422, detail=f"URL is longer than {MAX_URL_LENGTH} characters.")
    try:
        result = analyse(url, req.model, req.check_reputation)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")
    result.update(save_scan(result))
    return result


@app.post("/api/sensitivity")
def sensitivity(req: SensitivityRequest):
    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=422, detail="Enter a URL to analyze.")
    if len(url) > MAX_URL_LENGTH:
        raise HTTPException(status_code=422, detail=f"URL is longer than {MAX_URL_LENGTH} characters.")
    try:
        explainer = get_explainer(req.model)
        with _explainer_lock:
            result = analyze_feature_sensitivity(explainer, url)
        return jsonable(result)
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sensitivity analysis failed: {exc}")


@app.get("/api/reliability")
def reliability():
    if not RELIABILITY_PATH.exists():
        return {
            "status": "not_generated",
            "message": "Reliability report has not been generated. Run scripts/reliability_eval.py first.",
            "models": [],
            "confidence_bands": [],
            "fragility_by_label": [],
            "test_size": 0,
        }

    with RELIABILITY_PATH.open("r", encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))
    if not records:
        return {
            "status": "not_generated",
            "message": "Reliability report contains no results. Run scripts/reliability_eval.py again.",
            "models": [],
            "confidence_bands": [],
            "fragility_by_label": [],
            "test_size": 0,
        }

    count_fields = {
        "test_count",
        "fragile_count_legitimate",
        "test_count_legitimate",
        "fragile_count_phishing",
        "test_count_phishing",
    }
    numeric_fields = count_fields | {
        "accuracy",
        "mean_confidence",
        "fragile_rate_legitimate",
        "fragile_rate_phishing",
    }
    for row in records:
        for field in numeric_fields:
            value = row.get(field, "")
            if value == "":
                row[field] = None
            elif field in count_fields:
                row[field] = int(float(value))
            else:
                parsed_value = float(value)
                row[field] = parsed_value if math.isfinite(parsed_value) else None

    models_by_slug = {}
    for row in records:
        model = models_by_slug.setdefault(
            row["model"],
            {"slug": row["model"], "label": row["model_label"], "points": []},
        )
        model["points"].append({
            "band": row["confidence_band"],
            "accuracy": row["accuracy"],
            "count": row["test_count"],
        })

    fragility = []
    seen_models = set()
    for row in records:
        if row["model"] in seen_models:
            continue
        seen_models.add(row["model"])
        fragility.append({
            "model": row["model"],
            "model_label": row["model_label"],
            "legitimate": {
                "fragile_count": row["fragile_count_legitimate"],
                "test_count": row["test_count_legitimate"],
                "fragile_rate": row["fragile_rate_legitimate"],
            },
            "phishing": {
                "fragile_count": row["fragile_count_phishing"],
                "test_count": row["test_count_phishing"],
                "fragile_rate": row["fragile_rate_phishing"],
            },
        })
    return {
        "status": "ready",
        "models": list(models_by_slug.values()),
        "confidence_bands": records,
        "fragility_by_label": fragility,
        "test_size": records[0]["test_count_legitimate"] + records[0]["test_count_phishing"],
        "fragile_definition": records[0]["fragile_definition"],
    }


@app.get("/api/reliability/detail")
def reliability_detail(model: str, band: str):
    if model not in MODEL_CHOICES:
        raise HTTPException(status_code=422, detail="Unknown reliability model.")
    valid_bands = {label for _, _, label in CONFIDENCE_BANDS}
    if band not in valid_bands:
        raise HTTPException(status_code=422, detail="Unknown confidence band.")
    if not RELIABILITY_DETAIL_PATH.exists():
        return {
            "status": "not_generated",
            "message": "URL details have not been generated. Run scripts/reliability_eval.py first.",
            "model": model,
            "band": band,
            "rows": [],
        }

    rows = []
    with RELIABILITY_DETAIL_PATH.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row.get("model") != model or row.get("confidence_band") != band:
                continue
            rows.append({
                "model": row["model"],
                "url": row["url"],
                "true_label": row["true_label"],
                "predicted_probability": float(row["predicted_probability"]),
                "confidence_band": row["confidence_band"],
            })
            if len(rows) == 50:
                break

    return {
        "status": "ready",
        "model": model,
        "band": band,
        "count": len(rows),
        "rows": rows,
    }


@app.post("/api/bulk")
async def bulk(file: UploadFile = File(...), model: str = Form("random_forest")):
    raw = (await file.read()).decode("utf-8-sig", errors="replace")
    rows = list(csv.reader(io.StringIO(raw)))
    if not rows:
        raise HTTPException(status_code=422, detail="The file is empty.")

    header = [c.strip().lower() for c in rows[0]]
    if "url" in header:
        col = header.index("url")
        body = rows[1:]
    else:
        col = 0
        body = rows[1:] if header and header[0] in ("urls", "link", "links", "website") else rows

    urls = [r[col].strip() for r in body if len(r) > col and r[col].strip()]
    if not urls:
        raise HTTPException(status_code=422, detail="No URLs found. Use a CSV with a 'url' column.")
    truncated = len(urls) > MAX_BULK_ROWS
    urls = urls[:MAX_BULK_ROWS]

    results = []
    for url in urls:
        try:
            r = analyse(url, model, False, top_features=3)
            results.append({
                "url": url,
                "verdict": r["verdict"],
                "risk": r["risk"]["label"],
                "probability_phishing": r["probability_phishing"],
            })
        except Exception as exc:
            results.append({"url": url, "verdict": "error", "risk": str(exc), "probability_phishing": None})
    return {"count": len(results), "truncated": truncated, "limit": MAX_BULK_ROWS, "results": results}


@app.get("/api/history")
def history(limit: int = 100):
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM scans ORDER BY id DESC LIMIT ?", (min(limit, 500),)).fetchall()
    return [dict(r) for r in rows]


@app.delete("/api/history")
def clear_history():
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.execute("DELETE FROM scans")
        db.commit()
    return {"ok": True}


@app.get("/api/stats")
def stats():
    with closing(sqlite3.connect(DB_PATH)) as db:
        rows = db.execute("SELECT verdict, COUNT(*) FROM scans GROUP BY verdict").fetchall()
    counts = {v: n for v, n in rows}
    return {
        "total": sum(counts.values()),
        "phishing": counts.get("phishing", 0),
        "uncertain": counts.get("uncertain", 0) + counts.get("borderline", 0),
        "legitimate": counts.get("legitimate", 0),
    }


@app.get("/api/models")
def models():
    config = {}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)
    return {
        "models": [{"slug": k, "label": v} for k, v in MODEL_CHOICES.items()],
        "test_metrics": config.get("test_metrics", {}),
        "dataset_stats": config.get("dataset_stats", {}),
        "feature_count": config.get("feature_count", 67),
    }


@app.get("/api/model-info")
def model_info(model: str = "random_forest"):
    ex = get_explainer(model)
    return jsonable({
        "model": ex.model_type,
        "classes": ex.model_classes,
        "threshold": ex.default_threshold,
        "feature_count": len(ex.feature_columns),
        "has_shap": ex.has_shap,
    })


# Static front end (must be mounted last so /api/* routes win)
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
