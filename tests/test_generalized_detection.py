"""Tests for general structural URL triage and opt-in domain reputation."""

import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from domain_reputation import extract_hostname, lookup_virustotal_domain
from shap_explanations import PhishGuardExplainer


@pytest.fixture(scope="module")
def rf_explainer():
    return PhishGuardExplainer(model_type="random_forest")


def test_unseen_low_signal_url_is_not_reported_as_confident_phishing(rf_explainer):
    result = rf_explainer.predict_url("https://docs.python.org/3/library/urllib.parse.html")

    assert result["independent_risk_signals"] == []
    assert result["prediction_label"] != "PHISHING"
    if result["model_prediction_label"] == "PHISHING":
        assert result["prediction_label"] == "UNCERTAIN"


@pytest.mark.parametrize(
    "synthetic_url",
    [
        "http://account-verify-portal.example.org/session/restore",
        "http://service.example.com@account-check.invalid/secure",
    ],
)
def test_general_structural_signals_flag_synthetic_suspicious_urls(rf_explainer, synthetic_url):
    result = rf_explainer.predict_url(synthetic_url)

    assert result["independent_risk_signals"]
    assert result["prediction_label"] == "PHISHING"


def test_hostname_extraction_never_includes_url_path_or_query():
    assert extract_hostname("https://portal.example.test/path?token=private#section") == "portal.example.test"
    assert extract_hostname("not a url") == ""


def test_reputation_lookup_is_disabled_without_an_api_key(monkeypatch):
    monkeypatch.delenv("PHISHGUARD_VT_API_KEY", raising=False)
    with patch("domain_reputation.urlopen") as network_call:
        result = lookup_virustotal_domain("portal.example.test")

    assert result["status"] == "not_configured"
    network_call.assert_not_called()


def test_virustotal_receives_only_hostname_and_returns_detection_counts():
    response_payload = {
        "data": {
            "attributes": {
                "last_analysis_stats": {
                    "malicious": 3,
                    "suspicious": 1,
                    "harmless": 20,
                    "undetected": 5,
                }
            }
        }
    }
    response = io.BytesIO(json.dumps(response_payload).encode("utf-8"))
    with patch("domain_reputation.urlopen", return_value=response) as network_call:
        result = lookup_virustotal_domain(
            extract_hostname("https://portal.example.test/login?token=private"),
            api_key="test-key",
        )

    request = network_call.call_args.args[0]
    assert request.full_url == "https://www.virustotal.com/api/v3/domains/portal.example.test"
    assert request.get_header("X-apikey") == "test-key"
    assert result["status"] == "flagged"
    assert result["malicious"] == 3
    assert result["suspicious"] == 1
