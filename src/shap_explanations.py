"""
PhishGuard AI - Explainable AI (SHAP) Module

Provides per-prediction and global explanations for PhishGuard AI models:
1. Verifies model.classes_ before indexing predict_proba() and SHAP outputs.
2. Supports XGBoost (TreeExplainer), Random Forest (TreeExplainer), and
   Logistic Regression Pipelines (LinearExplainer / standardized coef).
3. Separates positive phishing indicators from legitimate indicators,
   computes model confidence & uncertainty flags, and produces a readable
   classification explanation.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

sys.path.insert(0, str(Path(__file__).parent))
from improved_feature_extraction import (
    extract_enhanced_url_features,
    extract_url_diagnostics,
)

# Human-readable labels for key URL features
FEATURE_DESCRIPTIONS: Dict[str, str] = {
    'is_https': 'HTTPS protocol indicator',
    'has_nonempty_path': 'URL contains a non-empty path',
    'path_length': 'URL path length',
    'path_depth': 'URL path segment depth',
    'num_slashes': 'Total slash count in URL',
    'url_length': 'Total URL length',
    'domain_length': 'Hostname length',
    'num_subdomains': 'Number of subdomains',
    'has_nested_subdomains': 'Nested subdomains (>1)',
    'num_hyphens_in_domain': 'Hyphens in hostname',
    'num_digits_in_domain': 'Digits in hostname',
    'domain_digit_ratio': 'Digit ratio in hostname',
    'has_suspicious_tld': 'High-risk/abused TLD',
    'is_free_hosting_domain': 'Free hosting / dynamic DNS platform',
    'has_misplaced_tld': 'TLD token embedded in subdomain',
    'is_ip_address': 'IP address used instead of domain',
    'has_port': 'Explicit port number in URL',
    'has_url_shortener': 'Known URL shortener domain',
    'has_userinfo_in_url': '@ userinfo credential-masking syntax',
    'has_punycode': 'Punycode (IDN xn--) domain',
    'suspicious_keyword_count': 'Total suspicious keywords detected',
    'suspicious_keywords_in_domain': 'Suspicious keywords in hostname',
    'suspicious_keywords_in_path': 'Suspicious keywords in path/query',
    'kw_auth_count': 'Authentication keywords (login/signin/auth)',
    'kw_security_count': 'Security/verification keywords (secure/verify/confirm)',
    'kw_account_count': 'Account/credential keywords',
    'kw_financial_count': 'Financial/payment keywords',
    'kw_urgency_reward_count': 'Urgency or prize/reward keywords',
    'high_risk_keyword_combo': 'High-risk keyword category combination',
    'brand_mention_count': 'Recognized brand names mentioned',
    'has_brand_in_subdomain': 'Target brand name placed in subdomain',
    'has_brand_in_domain_spoof': 'Target brand spoofed in non-official domain',
    'has_brand_in_path': 'Target brand name placed in URL path/query',
    'has_brand_with_suspicious_keyword': 'Non-official brand mention paired with suspicious keywords',
    'is_official_brand_domain': 'Matches known official brand domain',
    'has_www': 'Hostname starts with www.',
    'entropy': 'Overall URL Shannon entropy',
    'domain_entropy': 'Hostname Shannon entropy',
    'consonant_vowel_ratio': 'Hostname consonant-to-vowel ratio',
    'special_char_ratio': 'Special character ratio in URL',
    'digit_ratio': 'Digit ratio in URL',
    'letter_ratio': 'Letter ratio in URL',
    'num_dots': 'Dot count in URL',
    'num_hyphens': 'Hyphen count in URL',
    'num_query_params': 'Query parameter count',
    'query_length': 'Query string length',
    'encoding_ratio': 'Percent-encoding ratio',
    'has_https_in_domain_or_path': 'Misleading "https" text inside domain/path',
    'has_suspicious_file_ext': 'Executable/script file extension in path',
}


class PhishGuardExplainer:
    """SHAP-based explainer and predictor for improved PhishGuard AI models."""

    @staticmethod
    def _independent_risk_signals(features: Dict[str, Any]) -> List[str]:
        """Find structural risk evidence independent of the model score."""
        signals: List[str] = []
        if features.get('has_userinfo_in_url'):
            signals.append('userinfo credential-masking syntax')
        if features.get('has_punycode'):
            signals.append('punycode hostname')
        if features.get('has_misplaced_tld'):
            signals.append('TLD-like token in a subdomain')
        if features.get('has_brand_in_subdomain') or features.get('has_brand_in_domain_spoof'):
            signals.append('brand token on a non-official domain')
        if features.get('is_ip_address') and features.get('suspicious_keyword_count', 0) > 0:
            signals.append('IP-address host combined with suspicious URL terms')

        keyword_categories = sum(
            bool(features.get(name, 0))
            for name in (
                'kw_auth_count',
                'kw_security_count',
                'kw_account_count',
                'kw_financial_count',
                'kw_urgency_reward_count',
            )
        )
        if features.get('suspicious_keyword_count', 0) >= 2 and keyword_categories >= 2:
            signals.append('multiple suspicious keyword categories')
        elif (
            features.get('suspicious_keyword_count', 0) >= 2
            and not features.get('is_https')
        ):
            signals.append('multiple suspicious terms over unencrypted HTTP')
        if (
            features.get('has_url_shortener')
            and features.get('suspicious_keyword_count', 0) > 0
        ):
            signals.append('URL shortener combined with suspicious URL terms')
        if (
            features.get('has_suspicious_tld')
            and features.get('suspicious_keyword_count', 0) > 0
        ):
            signals.append('high-abuse TLD combined with suspicious URL terms')
        return signals

    def __init__(
        self,
        model_path: Optional[str] = None,
        features_path: Optional[str] = None,
        config_path: Optional[str] = None,
        model_type: Optional[str] = None,
        phishing_label: int = 1,
        legitimate_label: int = 0,
    ):
        self.has_shap = HAS_SHAP
        self.phishing_label = phishing_label
        self.legitimate_label = legitimate_label

        improved_dir = Path('models/improved')
        cfg_file = Path(config_path) if config_path else improved_dir / 'training_config_improved.json'
        self.config: Dict[str, Any] = {}
        if cfg_file.exists():
            with open(cfg_file, 'r') as f:
                self.config = json.load(f)

        if model_type is None:
            model_type = self.config.get('best_model_slug', 'xgboost')
        self.model_type = model_type

        if model_path and Path(model_path).exists():
            self.model = joblib.load(model_path)
        else:
            candidate = improved_dir / f'{model_type}_improved.pkl'
            if not candidate.exists():
                for fallback in ('xgboost_improved.pkl', 'random_forest_improved.pkl', 'logistic_regression_improved.pkl'):
                    if (improved_dir / fallback).exists():
                        candidate = improved_dir / fallback
                        self.model_type = fallback.replace('_improved.pkl', '')
                        break
            if not candidate.exists():
                raise FileNotFoundError(f"Improved model not found at {candidate}")
            self.model = joblib.load(candidate)

        feat_file = Path(features_path) if features_path else improved_dir / 'feature_columns_improved.json'
        with open(feat_file, 'r') as f:
            self.feature_columns: List[str] = json.load(f)

        # Verify model.classes_ explicitly
        if not hasattr(self.model, 'classes_'):
            raise AttributeError("Loaded model does not expose classes_")
        classes = list(self.model.classes_)
        if self.phishing_label not in classes or self.legitimate_label not in classes:
            raise ValueError(
                f"Expected labels ({self.legitimate_label}, {self.phishing_label}) not in model.classes_={classes}"
            )
        self.model_classes = [int(c) for c in classes]
        self.phishing_class_idx = classes.index(self.phishing_label)
        self.legitimate_class_idx = classes.index(self.legitimate_label)

        thresholds = self.config.get('thresholds', {})
        self.default_threshold = float(thresholds.get(self.model_type, 0.5))

        self.explainer = None
        if self.has_shap:
            self._initialize_shap_explainer()

    def _initialize_shap_explainer(self):
        """Initialize the appropriate SHAP explainer for the loaded model."""
        try:
            if hasattr(self.model, 'named_steps') and 'classifier' in self.model.named_steps:
                clf = self.model.named_steps['classifier']
                bg = np.zeros((1, len(self.feature_columns)))
                self.explainer = shap.LinearExplainer(clf, bg)
            elif hasattr(self.model, 'feature_importances_'):
                self.explainer = shap.TreeExplainer(self.model)
            else:
                self.explainer = None
        except Exception:
            self.explainer = None

    def extract_features_for_url(self, url: str) -> pd.DataFrame:
        """Extract strictly ordered numeric features matching training columns."""
        feats = extract_enhanced_url_features(url)
        row = {col: feats.get(col, 0) for col in self.feature_columns}
        return pd.DataFrame([row], columns=self.feature_columns)

    def predict_url(self, url: str, threshold: Optional[float] = None) -> Dict[str, Any]:
        """Predict phishing vs legitimate probability using verified class indices."""
        thr = self.default_threshold if threshold is None else float(threshold)
        features_df = self.extract_features_for_url(url)
        diagnostics = extract_url_diagnostics(url)

        proba = self.model.predict_proba(features_df)[0]
        prob_phishing = float(proba[self.phishing_class_idx])
        prob_legitimate = float(proba[self.legitimate_class_idx])

        prediction = self.phishing_label if prob_phishing >= thr else self.legitimate_label
        model_prediction_label = 'PHISHING' if prediction == self.phishing_label else 'LEGITIMATE'
        risk_signals = self._independent_risk_signals(features_df.iloc[0].to_dict())
        prediction_label = model_prediction_label
        if (prediction == self.phishing_label) != bool(risk_signals):
            prediction_label = 'UNCERTAIN'
        confidence = prob_phishing if prediction == self.phishing_label else prob_legitimate
        is_uncertain = (
            prediction_label == 'UNCERTAIN'
            or (0.35 <= prob_phishing <= 0.65)
            or (abs(prob_phishing - thr) < 0.12)
        )

        return {
            'url': url,
            'prediction': int(prediction),
            'prediction_label': prediction_label,
            'model_prediction_label': model_prediction_label,
            'probability_phishing': prob_phishing,
            'probability_legitimate': prob_legitimate,
            'confidence': float(confidence),
            'is_uncertain': bool(is_uncertain),
            'independent_risk_signals': risk_signals,
            'threshold': thr,
            'model_classes': [int(c) for c in self.model.classes_],
            'features': features_df.iloc[0].to_dict(),
            'diagnostics': diagnostics,
        }

    def _compute_shap_vector(self, features_df: pd.DataFrame) -> Optional[np.ndarray]:
        """Compute 1D SHAP value vector aligned with self.phishing_class_idx."""
        if not self.has_shap or self.explainer is None:
            return None
        try:
            if hasattr(self.model, 'named_steps') and 'scaler' in self.model.named_steps:
                X_in = self.model.named_steps['scaler'].transform(features_df)
                shap_vals = self.explainer.shap_values(X_in)
            else:
                shap_vals = self.explainer.shap_values(features_df)

            if isinstance(shap_vals, list):
                arr = np.asarray(shap_vals[self.phishing_class_idx])
                return arr[0].astype(float)

            arr = np.asarray(shap_vals)
            if arr.ndim == 3:
                # Shape (n_samples, n_features, n_classes)
                return arr[0, :, self.phishing_class_idx].astype(float)
            if arr.ndim == 2:
                # Shape (n_samples, n_features)
                return arr[0].astype(float)
            return arr.ravel().astype(float)
        except Exception:
            return None

    @staticmethod
    def _describe_contribution(feature: str, value: float, shap_val: float, diagnostics: Dict[str, Any]) -> str:
        """Build a concise human-readable description for a feature's contribution."""
        base = FEATURE_DESCRIPTIONS.get(feature, feature.replace('_', ' ').capitalize())
        if feature == 'is_https':
            return 'Uses HTTPS protocol' if value == 1 else 'Uses unencrypted HTTP (no HTTPS)'
        if feature == 'has_brand_in_subdomain' and value == 1:
            brands = ', '.join(diagnostics.get('detected_brands', [])) or 'brand'
            return f'Brand impersonation in subdomain ({brands})'
        if feature == 'has_brand_in_domain_spoof' and value == 1:
            brands = ', '.join(diagnostics.get('detected_brands', [])) or 'brand'
            return f'Brand name combined into non-official domain ({brands})'
        if feature == 'is_official_brand_domain' and value == 1:
            brands = ', '.join(diagnostics.get('detected_brands', [])) or 'brand'
            return f'Official brand domain verified ({brands})'
        if feature == 'suspicious_keyword_count' and value > 0:
            kws = ', '.join(diagnostics.get('matched_keywords', [])[:5])
            return f'{int(value)} suspicious keyword(s) detected ({kws})'
        if feature == 'is_free_hosting_domain' and value == 1:
            return f"Hosted on free/shared hosting platform ({diagnostics.get('registrable_domain', '')})"
        if feature == 'has_nonempty_path':
            return 'Contains URL path' if value == 1 else 'Root/homepage URL (no path)'
        if isinstance(value, float) and not value.is_integer():
            return f"{base}: {value:.2f}"
        return f"{base}: {int(value) if float(value).is_integer() else value:.2f}"

    def explain_prediction(self, url: str, threshold: Optional[float] = None, top_features: int = 10) -> Dict[str, Any]:
        """
        Produce full prediction + SHAP breakdown:
        - top important extracted features
        - positive phishing indicators (shap_value > 0)
        - legitimate indicators (shap_value < 0)
        - model confidence & uncertainty flag
        - plain-English explanation of the final classification
        """
        pred = self.predict_url(url, threshold=threshold)
        features_df = self.extract_features_for_url(url)
        diagnostics = pred['diagnostics']
        shap_vec = self._compute_shap_vector(features_df)

        contributions: List[Dict[str, Any]] = []
        used_shap = shap_vec is not None and len(shap_vec) == len(self.feature_columns)

        if used_shap:
            for feat, sv in zip(self.feature_columns, shap_vec):
                fval = float(pred['features'].get(feat, 0.0))
                contributions.append({
                    'feature': feat,
                    'feature_value': fval,
                    'shap_value': float(sv),
                    'abs_importance': abs(float(sv)),
                    'direction': 'phishing' if sv > 0 else ('legitimate' if sv < 0 else 'neutral'),
                    'description': self._describe_contribution(feat, fval, float(sv), diagnostics),
                })
            contributions.sort(key=lambda x: x['abs_importance'], reverse=True)
        else:
            # Deterministic fallback using model global importances
            if hasattr(self.model, 'feature_importances_'):
                imps = self.model.feature_importances_
            else:
                imps = np.ones(len(self.feature_columns)) / len(self.feature_columns)
            for feat, imp in zip(self.feature_columns, imps):
                fval = float(pred['features'].get(feat, 0.0))
                contributions.append({
                    'feature': feat,
                    'feature_value': fval,
                    'shap_value': 0.0,
                    'abs_importance': float(imp),
                    'direction': 'neutral',
                    'description': self._describe_contribution(feat, fval, 0.0, diagnostics),
                })
            contributions.sort(key=lambda x: x['abs_importance'], reverse=True)

        phishing_indicators = [c for c in contributions if c['shap_value'] > 0][:5]
        legitimate_indicators = [c for c in contributions if c['shap_value'] < 0][:5]

        # Build concise narrative summary
        p_phish_pct = pred['probability_phishing'] * 100
        p_legit_pct = pred['probability_legitimate'] * 100
        phish_reasons = '; '.join(c['description'] for c in phishing_indicators[:3]) or 'none prominent'
        legit_reasons = '; '.join(c['description'] for c in legitimate_indicators[:3]) or 'none prominent'

        summary = (
            f"Classified as {pred['prediction_label']} "
            f"(Phishing probability: {p_phish_pct:.2f}%, Legitimate probability: {p_legit_pct:.2f}%, "
            f"Threshold: {pred['threshold']*100:.0f}%). "
            f"Top phishing risk signals: {phish_reasons}. "
            f"Top legitimate signals: {legit_reasons}."
        )
        if pred['is_uncertain']:
            summary += " Note: Model confidence is moderate/borderline; treat this result with extra caution."

        return {
            **pred,
            'has_shap': used_shap,
            'top_features': contributions[:top_features],
            'phishing_indicators': phishing_indicators,
            'legitimate_indicators': legitimate_indicators,
            'all_contributions': contributions,
            'explanation_summary': summary,
        }
