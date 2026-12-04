import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from sensitivity import analyze_feature_sensitivity, evaluate_model_reliability


class _FakeShap:
    def shap_values(self, features):
        return np.tile(np.array([[1.0, 0.1]]), (len(features), 1))


class _FakeModel:
    classes_ = [1, 0]

    def predict_proba(self, features):
        probability_phishing = np.clip(
            0.5 + 0.2 * (features["feature"].to_numpy(dtype=float) - 1.0),
            0.0,
            1.0,
        )
        return np.column_stack((probability_phishing, 1.0 - probability_phishing))


class _FakeExplainer:
    feature_columns = ["feature", "other"]
    phishing_label = 1
    legitimate_label = 0
    phishing_class_idx = 0
    model_type = "fake_model"
    default_threshold = 0.5
    has_shap = True
    explainer = _FakeShap()
    model = _FakeModel()

    def explain_prediction(self, url, top_features=10):
        features = {"feature": 1.0, "other": 0.0}
        probability = float(self.model.predict_proba(pd.DataFrame([features]))[0, 0])
        return {
            "url": url,
            "model_prediction_label": "PHISHING" if probability >= 0.5 else "LEGITIMATE",
            "probability_phishing": probability,
            "threshold": 0.5,
            "features": features,
            "has_shap": True,
            "top_features": [
                {
                    "feature": "feature",
                    "feature_value": 1.0,
                    "shap_value": 0.2,
                    "description": "Test feature",
                }
            ][:top_features],
        }


def test_sensitivity_reports_numeric_deltas_and_threshold_fragility_without_new_url():
    url = "https://portal.example.test/path"
    report = analyze_feature_sensitivity(_FakeExplainer(), url)

    assert report["url"] == url
    assert report["fragile"] is True
    assert report["features"][0]["feature_value_minus"] == 0.9
    assert report["features"][0]["feature_value_plus"] == 1.1
    assert report["features"][0]["fragile"] is True
    assert "sensitive to small numeric changes" in report["confidence_caveat"]
    assert not any("modified_url" in key or "adversarial_url" in key for key in report)


def test_reliability_uses_model_class_mapping_and_reports_label_fragility():
    explainer = _FakeExplainer()
    features = pd.DataFrame({
        "feature": [0.0, 1.0, 2.0, 3.0],
        "other": [0.0, 0.0, 0.0, 0.0],
    })
    labels = np.array([0, 1, 1, 0])

    report = evaluate_model_reliability(
        [explainer],
        features,
        labels,
        top_features=1,
        batch_size=2,
    )

    low_confidence = report.loc[
        report["confidence_band"] == "50-60%"
    ].iloc[0]
    high_confidence = report.loc[
        report["confidence_band"] == "90-100%"
    ].iloc[0]
    assert low_confidence["test_count"] == 1
    assert low_confidence["fragile_count_phishing"] == 1
    assert high_confidence["test_count"] == 1
    assert high_confidence["accuracy"] == 0.0


def test_reliability_details_preserve_test_urls_and_true_labels():
    urls = [
        "https://test-0.example.test/",
        "https://test-1.example.test/",
        "https://test-2.example.test/",
        "https://test-3.example.test/",
    ]
    features = pd.DataFrame({
        "feature": [0.0, 1.0, 2.0, 3.0],
        "other": [0.0, 0.0, 0.0, 0.0],
    })

    _, details = evaluate_model_reliability(
        [_FakeExplainer()],
        features,
        [0, 1, 1, 0],
        urls=urls,
        include_details=True,
        top_features=1,
        batch_size=2,
    )

    assert details["url"].tolist() == urls
    assert details.columns.tolist() == [
        "model",
        "url",
        "true_label",
        "predicted_probability",
        "confidence_band",
    ]
    assert details["true_label"].tolist() == [
        "Legitimate",
        "Phishing",
        "Phishing",
        "Legitimate",
    ]
    assert details["confidence_band"].tolist() == [
        "70-80%",
        "50-60%",
        "70-80%",
        "90-100%",
    ]
    assert len(details) == len(urls)
