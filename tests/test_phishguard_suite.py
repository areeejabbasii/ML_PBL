"""
PhishGuard AI - Comprehensive Regression & Security Test Suite (Phase 6)

Covers:
1. Pipeline & model.classes_ probability-mapping invariants.
2. Previously misclassified examples (synthetic test labels on reserved domains).
3. Legitimate URLs.
4. Simulated suspicious / phishing-like URLs (synthetic test labels).
5. Unseen URLs and malformed/edge-case inputs.
6. SHAP explainability outputs and feature consistency.

Note: Reserved domains such as example.com / example.org / example.net are used
strictly as synthetic test fixtures and do not represent actual malicious sites.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from improved_feature_extraction import (
    extract_enhanced_url_features,
    extract_url_diagnostics,
    get_enhanced_feature_names,
)
from shap_explanations import PhishGuardExplainer


@pytest.fixture(scope="module")
def rf_explainer():
    return PhishGuardExplainer(model_type="random_forest")


@pytest.fixture(scope="module")
def xgb_explainer():
    return PhishGuardExplainer(model_type="xgboost")


@pytest.fixture(scope="module")
def lr_explainer():
    return PhishGuardExplainer(model_type="logistic_regression")


# ---------------------------------------------------------------------------
# 1. Pipeline & Class Probability Mapping Invariants
# ---------------------------------------------------------------------------

def test_training_config_and_feature_schema():
    cfg_path = ROOT_DIR / "models" / "improved" / "training_config_improved.json"
    feat_path = ROOT_DIR / "models" / "improved" / "feature_columns_improved.json"
    assert cfg_path.exists(), "training_config_improved.json must exist"
    assert feat_path.exists(), "feature_columns_improved.json must exist"

    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    with open(feat_path, "r") as f:
        feat_cols = json.load(f)

    assert cfg["class_mapping"] == {"0": "Legitimate", "1": "Phishing"}
    assert cfg["positive_class"] == 1
    assert cfg["negative_class"] == 0
    assert feat_cols == get_enhanced_feature_names()
    assert len(feat_cols) == 67


@pytest.mark.parametrize("model_type", ["random_forest", "xgboost", "logistic_regression"])
def test_model_classes_verified_and_probabilities_sum_to_one(model_type):
    exp = PhishGuardExplainer(model_type=model_type)
    assert exp.phishing_label in list(exp.model.classes_)
    assert exp.legitimate_label in list(exp.model.classes_)
    assert exp.phishing_class_idx == list(exp.model.classes_).index(1)
    assert exp.legitimate_class_idx == list(exp.model.classes_).index(0)

    res = exp.predict_url("https://www.google.com")
    assert abs((res["probability_phishing"] + res["probability_legitimate"]) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# 2. Previously Misclassified Examples (Synthetic Labels on Reserved Domains)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_type", ["random_forest", "xgboost", "logistic_regression"])
@pytest.mark.parametrize(
    "synthetic_suspicious_url",
    [
        # Synthetic test fixtures using reserved example.com domain
        "http://paypal-secure-login.example.com",
        "http://free-prize-claim.example.com",
        "https://paypal-secure-login.example.com",
    ],
)
def test_previously_misclassified_synthetic_urls_detected(model_type, synthetic_suspicious_url):
    exp = PhishGuardExplainer(model_type=model_type)
    res = exp.predict_url(synthetic_suspicious_url)
    assert res["prediction_label"] == "PHISHING", (
        f"{model_type} missed synthetic suspicious URL {synthetic_suspicious_url}: "
        f"p_phish={res['probability_phishing']:.4f}"
    )
    assert res["probability_phishing"] >= 0.75


# ---------------------------------------------------------------------------
# 3. Legitimate URLs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "legit_url",
    [
        "https://www.google.com",
        "https://www.wikipedia.org",
        "https://www.python.org",
        "https://www.microsoft.com",
        "https://www.apple.com",
        "https://www.bbc.co.uk",
        "https://www.paypal.com",
    ],
)
def test_legitimate_homepage_urls(rf_explainer, xgb_explainer, legit_url):
    for exp in (rf_explainer, xgb_explainer):
        res = exp.predict_url(legit_url)
        assert res["prediction_label"] == "LEGITIMATE", (
            f"{exp.model_type} false positive on {legit_url}: "
            f"p_phish={res['probability_phishing']:.4f}"
        )


def test_official_brand_domain_feature_accuracy():
    f_official = extract_enhanced_url_features("https://www.paypal.com/signin")
    f_spoof_sub = extract_enhanced_url_features("http://paypal-secure-login.example.com")
    f_spoof_dom = extract_enhanced_url_features("http://paypal-login-verify.example.org")

    assert f_official["is_official_brand_domain"] == 1
    assert f_official["has_brand_in_subdomain"] == 0
    assert f_official["has_brand_in_domain_spoof"] == 0

    assert f_spoof_sub["is_official_brand_domain"] == 0
    assert f_spoof_sub["has_brand_in_subdomain"] == 1
    assert f_spoof_sub["has_brand_with_suspicious_keyword"] == 1

    assert f_spoof_dom["is_official_brand_domain"] == 0
    assert f_spoof_dom["has_brand_in_subdomain"] == 1


# ---------------------------------------------------------------------------
# 4. Simulated Suspicious / Phishing-like URLs (Synthetic Test Labels)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "synthetic_url",
    [
        "http://amazon-account-verify.example.org",
        "http://apple-icloud-recovery.example.net",
        "http://paypal.com.secure-login.example.com",
        "http://192.168.1.1/admin/login.php",
        "http://10.0.0.1:8080/signin",
        "http://paypal.com@evil.tk/login",
        "http://payp%61l-secure-login.tk/verify",
        "http://xn--pple-43d.tk/login",
        "https://bit.ly/bank-verify-now",
        "https://secure-account-update.firebaseapp.com/login",
    ],
)
def test_simulated_suspicious_urls(rf_explainer, xgb_explainer, synthetic_url):
    for exp in (rf_explainer, xgb_explainer):
        res = exp.predict_url(synthetic_url)
        assert res["prediction_label"] == "PHISHING", (
            f"{exp.model_type} failed on synthetic suspicious URL {synthetic_url}: "
            f"p_phish={res['probability_phishing']:.4f}"
        )


# ---------------------------------------------------------------------------
# 5. Unseen URLs & Edge Cases
# ---------------------------------------------------------------------------

def test_edge_cases_do_not_crash_and_return_numeric_features(rf_explainer):
    edge_inputs = [
        "",
        None,
        "   ",
        "not_a_valid_url_###",
        "paypal-secure-login.example.com",
        "http://[2001:db8::1]:8080/login",
        "https://www.example.com/search?q=1&b=2&c=3#section",
        "https://very-" + ("long-" * 20) + "domain.example.com/path",
    ]
    for raw in edge_inputs:
        feats = extract_enhanced_url_features(raw)
        assert isinstance(feats, dict)
        assert len(feats) == 67
        assert all(isinstance(v, (int, float)) for v in feats.values())
        if isinstance(raw, str) and raw.strip():
            res = rf_explainer.predict_url(raw)
            assert 0.0 <= res["probability_phishing"] <= 1.0


def test_whitespace_normalization_consistency(rf_explainer):
    r1 = rf_explainer.predict_url("https://www.google.com")
    r2 = rf_explainer.predict_url("  https://www.google.com  ")
    assert r1["features"] == r2["features"]
    assert abs(r1["probability_phishing"] - r2["probability_phishing"]) < 1e-9


def test_public_suffix_and_ipv6_and_userinfo_features():
    f_uk = extract_enhanced_url_features("https://www.bbc.co.uk")
    assert f_uk["num_subdomains"] == 1
    assert f_uk["has_misplaced_tld"] == 0

    f_ip6 = extract_enhanced_url_features("http://[2001:db8::1]:8080/login")
    assert f_ip6["is_ip_address"] == 1
    assert f_ip6["has_port"] == 1

    f_ui = extract_enhanced_url_features("http://paypal.com@evil.tk/login")
    assert f_ui["has_userinfo_in_url"] == 1
    assert f_ui["has_brand_in_subdomain"] == 1
    assert f_ui["is_official_brand_domain"] == 0

    # Ensure ordinary words don't trigger noisy short keywords/brands
    f_clean = extract_enhanced_url_features("https://www.example.com")
    diag = extract_url_diagnostics("https://www.example.com")
    assert diag["detected_brands"] == []
    assert f_clean["brand_mention_count"] == 0
    assert f_clean["suspicious_keyword_count"] == 0


# ---------------------------------------------------------------------------
# 6. SHAP Explainability Contract
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_type", ["random_forest", "xgboost", "logistic_regression"])
def test_shap_explanation_structure(model_type):
    exp = PhishGuardExplainer(model_type=model_type)
    res = exp.explain_prediction("http://paypal-secure-login.example.com", top_features=8)
    assert res["has_shap"] is True
    assert len(res["top_features"]) == 8
    assert len(res["phishing_indicators"]) > 0
    assert isinstance(res["legitimate_indicators"], list)
    assert 0.0 <= res["confidence"] <= 1.0
    assert "PHISHING" in res["explanation_summary"]
