"""
PhishGuard AI - Application Test Script
Verifies legacy artifacts remain intact and tests the improved prediction & SHAP pipeline.
"""

import json
import sys
from pathlib import Path

print("=" * 70)
print("PhishGuard AI - Application Test Script")
print("=" * 70)

required_files = [
    "app.py",
    "models/random_forest.pkl",
    "models/scaler.pkl",
    "models/feature_columns.json",
    "models/improved/random_forest_improved.pkl",
    "models/improved/xgboost_improved.pkl",
    "models/improved/logistic_regression_improved.pkl",
    "models/improved/feature_columns_improved.json",
    "models/improved/thresholds_improved.json",
    "models/improved/training_config_improved.json",
    "src/feature_extraction.py",
    "src/improved_feature_extraction.py",
    "src/shap_explanations.py",
]

all_ok = True
for fp in required_files:
    if Path(fp).exists():
        print(f"[OK] {fp}")
    else:
        print(f"[MISSING] {fp}")
        all_ok = False

sys.path.insert(0, "src")
from shap_explanations import PhishGuardExplainer

explainer = PhishGuardExplainer(model_type="random_forest")
print(f"\nLoaded improved model: {explainer.model_type}, classes_={explainer.model_classes}, threshold={explainer.default_threshold}")

test_cases = [
    ("https://www.google.com", "LEGITIMATE"),
    ("http://paypal-secure-login.example.com", "PHISHING"),
    ("http://free-prize-claim.example.com", "PHISHING"),
]

for url, expected in test_cases:
    res = explainer.explain_prediction(url, top_features=5)
    ok = res["prediction_label"] == expected
    all_ok = all_ok and ok
    print(
        f"[{'PASS' if ok else 'FAIL'}] {url} -> {res['prediction_label']} "
        f"(Phishing={res['probability_phishing']*100:.2f}%, Legitimate={res['probability_legitimate']*100:.2f}%, "
        f"SHAP={res['has_shap']})"
    )

print("=" * 70)
sys.exit(0 if all_ok else 1)
