"""
PhishGuard AI - Streamlit Web Application
Real-time URL phishing risk analysis with SHAP explainability.

Safety & Design Notes:
- Analyzes URL strings locally without visiting or resolving any URL.
- Uses models/improved/ artifacts with verified model.classes_ mapping.
- Displays uncertainty warnings and never guarantees a website is safe.
"""

import json
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from shap_explanations import PhishGuardExplainer
from domain_reputation import ReputationLookupError, lookup_virustotal_domain


st.set_page_config(
    page_title="PhishGuard AI - Phishing URL Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    :root { color-scheme: light; }
    .stApp, [data-testid="stAppViewContainer"] { background: #f4f7fb; }
    [data-testid="stHeader"] { background: #f4f7fb; }
    .main .block-container {
        max-width: 1240px;
        padding: 3.4rem 2.4rem 3rem;
    }
    h1, h2, h3, h4, p, label { color: #172033; }
    .app-hero {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        padding: 1.4rem 1.7rem;
        margin-bottom: 1.5rem;
        border: 1px solid #dce5ef;
        border-radius: 20px;
        background: linear-gradient(120deg, #ffffff 0%, #eef8f7 100%);
        box-shadow: 0 12px 30px rgba(27, 49, 74, 0.07);
    }
    .hero-brand { display: flex; align-items: center; gap: 1rem; flex: 1 1 340px; min-width: 0; }
    .hero-icon {
        display: grid;
        place-items: center;
        width: 3.2rem;
        height: 3.2rem;
        border-radius: 16px;
        background: #d7f3ee;
        font-size: 1.8rem;
    }
    .hero-title { margin: 0; color: #102a43; font-size: 1.9rem; font-weight: 750; white-space: nowrap; }
    .hero-subtitle { margin: .25rem 0 0; color: #52657a; font-size: .98rem; }
    .hero-badge {
        padding: .55rem .85rem;
        border: 1px solid #b8e4dc;
        border-radius: 999px;
        background: #f1fbf8;
        color: #11675f;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .04em;
        white-space: nowrap;
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e0e7ef;
    }
    [data-testid="stSidebar"] * { color: #24364b; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #52657a; }
    [data-testid="stSidebar"] code {
        color: #0f766e;
        background: #edf7f5;
    }
    [data-testid="stTabs"] button {
        color: #52657a;
        font-weight: 650;
    }
    [data-testid="stTabs"] button[aria-selected="true"] { color: #0f766e; }
    .stButton > button {
        min-height: 2.7rem;
        border: 1px solid #d8e2ed;
        border-radius: 11px;
        background: #ffffff;
        color: #24364b;
        font-weight: 650;
        transition: all .15s ease;
    }
    .stButton > button:hover {
        border-color: #0f766e;
        color: #0f766e;
        box-shadow: 0 5px 14px rgba(15, 118, 110, .12);
    }
    [data-testid="stTextInput"] input {
        min-height: 3rem;
        border: 1px solid #cbd7e4;
        border-radius: 12px;
        background: #ffffff;
        color: #172033;
    }
    .low-risk-box, .danger-box, .warning-box {
        padding: 1.25rem 1.4rem;
        margin: .8rem 0 1.1rem;
        border: 1px solid;
        border-left-width: 6px;
        border-radius: 16px;
        box-shadow: 0 8px 22px rgba(27, 49, 74, .06);
    }
    .low-risk-box { background: #f0faf4; border-color: #b7e4c7; border-left-color: #21864b; }
    .danger-box { background: #fff4f3; border-color: #f2c7c4; border-left-color: #cf3e4c; }
    .warning-box { background: #fff9eb; border-color: #f0dfb6; border-left-color: #c18413; }
    .low-risk-box h2, .danger-box h2, .warning-box h2 {
        margin: 0 0 .45rem !important;
        font-size: 1.35rem !important;
        line-height: 1.35 !important;
    }
    .low-risk-box h3, .danger-box h3, .warning-box h3 {
        margin: .3rem 0 .65rem !important;
        color: #24364b !important;
        font-size: 1rem !important;
    }
    .low-risk-box p, .danger-box p, .warning-box p {
        color: #35475b !important;
        line-height: 1.55;
    }
    .metric-container {
        min-height: 172px;
        padding: 1.15rem 1.2rem;
        margin: .55rem 0;
        border: 1px solid #e0e7ef;
        border-radius: 16px;
        background: #ffffff;
        box-shadow: 0 8px 22px rgba(27, 49, 74, .06);
    }
    .metric-container h4 { min-height: 5em; }
    .metric-container h2 { color: #172033 !important; font-size: 2rem !important; }
    .metric-container small { color: #718096 !important; }
    [data-testid="stMetric"] {
        padding: .85rem 1rem;
        border: 1px solid #e0e7ef;
        border-radius: 14px;
        background: #ffffff;
    }
    @media (max-width: 760px) {
        .main .block-container { padding: 2.4rem 1rem 2rem; }
        .app-hero { align-items: flex-start; flex-direction: column; padding: 1.1rem; }
        .hero-title { font-size: 1.55rem; white-space: normal; }
        .metric-container { min-height: 140px; }
    }
</style>
""", unsafe_allow_html=True)


MODEL_CHOICES = {
    "Random Forest (Best F1 / Lowest FPR)": "random_forest",
    "XGBoost (Lowest False Negative Rate)": "xgboost",
    "Logistic Regression (Fast Linear Baseline)": "logistic_regression",
}


@st.cache_resource
def load_explainer(model_type: str) -> PhishGuardExplainer:
    """Load improved model, verified class mapping, and SHAP explainer."""
    return PhishGuardExplainer(model_type=model_type)


@st.cache_data
def load_training_config() -> dict:
    """Load training metadata and held-out test metrics."""
    cfg_path = Path("models/improved/training_config_improved.json")
    if not cfg_path.exists():
        return {}
    with open(cfg_path, "r") as f:
        return json.load(f)


def get_risk_category(phishing_prob: float, threshold: float, is_uncertain: bool) -> tuple:
    """Map phishing probability and uncertainty to a calibrated risk tier."""
    if is_uncertain:
        return "MODERATE / UNCERTAIN RISK", "#e0a800", "⚠️"
    if phishing_prob >= 0.75:
        return "CRITICAL RISK", "#dc3545", "🚨"
    if phishing_prob >= threshold:
        return "HIGH RISK", "#fd7e14", "⚠️"
    if phishing_prob >= 0.25:
        return "MODERATE / UNCERTAIN RISK", "#e0a800", "⚠️"
    return "LOW RISK", "#2e7d32", "🛡️"


def display_prediction_result(result: dict):
    """Display probabilities, risk category, uncertainty warnings, and confidence gauge."""
    url = result["url"]
    p_phish = result["probability_phishing"]
    p_legit = result["probability_legitimate"]
    prob_phish_pct = p_phish * 100.0
    prob_legit_pct = p_legit * 100.0
    thr = result["threshold"]
    reputation = result.get("reputation", {})
    reputation_flagged = reputation.get("status") == "flagged"
    is_uncertain = result["is_uncertain"] and not reputation_flagged
    pred_label = "PHISHING" if reputation_flagged else result["prediction_label"]

    if reputation_flagged:
        risk_category, risk_color, risk_emoji = "EXTERNAL REPUTATION ALERT", "#dc3545", "🚨"
    else:
        risk_category, risk_color, risk_emoji = get_risk_category(p_phish, thr, is_uncertain)

    if reputation:
        if reputation_flagged:
            st.error(
                f"VirusTotal domain reputation: {reputation['message']} "
                f"(malicious: {reputation['malicious']}, suspicious: {reputation['suspicious']}). "
                "This external result is separate from the static model probabilities."
            )
        elif reputation.get("status") == "no_detections":
            st.info(reputation["message"])
        elif reputation.get("status") in (
            "not_configured", "no_record", "rate_limited", "configuration_error", "unavailable"
        ):
            st.warning(reputation["message"])
        elif reputation.get("status") == "error":
            st.warning(f"VirusTotal lookup failed: {reputation['message']} Static analysis is still shown.")

    if pred_label == "PHISHING":
        st.markdown(f"""
        <div class="danger-box">
            <h2 style="color: #dc3545; margin: 0;">🚨 SUSPICIOUS / PHISHING-LIKE URL DETECTED</h2>
            <h3 style="margin: 8px 0;">Risk Category: {risk_emoji} {risk_category}</h3>
            <p style="font-size: 1.05rem; margin: 8px 0;">
                <strong>{'VirusTotal reported detections for this domain.' if reputation_flagged else 'The URL model found risk patterns.'} Do not trust or submit credentials without independent verification.</strong>
            </p>
            <p style="font-size: 0.9rem; color: #555; margin: 4px 0;">
                Analyzed URL: <code>{html.escape(url)}</code>
            </p>
        </div>
        """, unsafe_allow_html=True)
    elif result["prediction_label"] == "UNCERTAIN":
        st.markdown(f"""
        <div class="warning-box">
            <h2 style="color: #856404; margin: 0;">⚠️ UNCERTAIN — VERIFY BEFORE TRUSTING</h2>
            <h3 style="margin: 8px 0;">Risk Category: {risk_emoji} {risk_category}</h3>
            <p style="font-size: 1.05rem; margin: 8px 0;">
                <strong>The model score and independent URL structure checks do not agree. This is not a legitimate/safe verdict; verify the domain using a trusted source.</strong>
            </p>
            <p style="font-size: 0.9rem; color: #555; margin: 4px 0;">
                Analyzed URL: <code>{html.escape(url)}</code>
            </p>
        </div>
        """, unsafe_allow_html=True)
    elif is_uncertain or p_phish >= 0.25:
        st.markdown(f"""
        <div class="warning-box">
            <h2 style="color: #856404; margin: 0;">⚠️ UNCERTAIN / BORDERLINE CLASSIFICATION</h2>
            <h3 style="margin: 8px 0;">Risk Category: {risk_emoji} {risk_category}</h3>
            <p style="font-size: 1.05rem; margin: 8px 0;">
                <strong>The model leans legitimate ({prob_legit_pct:.2f}%), but confidence is borderline or shows mixed risk signals. Treat this URL with caution and verify its source independently.</strong>
            </p>
            <p style="font-size: 0.9rem; color: #555; margin: 4px 0;">
                Analyzed URL: <code>{html.escape(url)}</code>
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="low-risk-box">
            <h2 style="color: #2e7d32; margin: 0;">🛡️ CLASSIFIED LEGITIMATE (NO GUARANTEE OF SAFETY)</h2>
            <h3 style="margin: 8px 0;">Risk Category: {risk_emoji} {risk_category}</h3>
            <p style="font-size: 1.05rem; margin: 8px 0;">
                <strong>No strong phishing patterns were detected in the URL string. However, automated URL analysis cannot guarantee a website is safe—always verify the domain and sender before entering sensitive information.</strong>
            </p>
            <p style="font-size: 0.9rem; color: #555; margin: 4px 0;">
                Analyzed URL: <code>{html.escape(url)}</code>
            </p>
        </div>
        """, unsafe_allow_html=True)

    if is_uncertain:
        st.warning(
            f"⚠️ **Model Uncertainty Warning**: Phishing probability ({prob_phish_pct:.2f}%) is close to "
            f"the decision threshold ({thr*100:.0f}%), in the uncertain zone, or lacks independent "
            "URL-structure evidence. "
            "Do not rely on this single prediction alone."
        )

    # Dataset scope reminder when path/HTTP inflates score
    feats = result["features"]
    if feats.get("has_nonempty_path", 0) == 1 or feats.get("is_https", 0) == 0:
        st.info(
            "ℹ️ **URL Scope Context**: The PhiUSIIL training dataset primarily contains HTTPS root/homepage URLs "
            "for legitimate sites, so legitimate URLs with deep paths, query parameters, or plain HTTP can "
            "receive elevated risk scores. Review the SHAP breakdown below to distinguish structural path length "
            "from genuine impersonation or obfuscation signals."
        )

    # Gauge + Probability metrics
    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob_phish_pct,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Phishing Probability (%)", 'font': {'size': 22}},
            delta={'reference': thr * 100.0, 'increasing': {'color': "#dc3545"}, 'decreasing': {'color': "#2e7d32"}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': risk_color},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "#adb5bd",
                'steps': [
                    {'range': [0, 25], 'color': '#d4edda'},
                    {'range': [25, 50], 'color': '#fff3cd'},
                    {'range': [50, 75], 'color': '#ffe5d9'},
                    {'range': [75, 100], 'color': '#f8d7da'},
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': thr * 100.0,
                },
            },
        ))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 📊 Prediction Probabilities & Model Confidence")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-container">
            <h4 style="color: #dc3545; margin: 0;">🚨 Phishing Probability</h4>
            <h2 style="margin: 8px 0;">{prob_phish_pct:.2f}%</h2>
            <small>Class {result['model_classes'].index(1)} (label=1)</small>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-container">
            <h4 style="color: #2e7d32; margin: 0;">🛡️ Legitimate Probability</h4>
            <h2 style="margin: 8px 0;">{prob_legit_pct:.2f}%</h2>
            <small>Class {result['model_classes'].index(0)} (label=0)</small>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-container">
            <h4 style="color: #1f77b4; margin: 0;">🎯 Model Confidence</h4>
            <h2 style="margin: 8px 0;">{result['confidence']*100:.2f}%</h2>
            <small>Decision threshold: {thr*100:.0f}%</small>
        </div>
        """, unsafe_allow_html=True)


def display_explainable_ai(result: dict):
    """Display SHAP explanation, positive phishing indicators, and legitimate indicators."""
    st.markdown("### 🧠 Explainable AI (SHAP Attribution)")
    st.markdown(f"**Explanation Summary:** {result['explanation_summary']}")

    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.markdown("#### 🔺 Positive Phishing Indicators (Increase Risk)")
        phish_inds = result.get("phishing_indicators", [])
        if phish_inds:
            for item in phish_inds:
                st.markdown(
                    f"- **{item['description']}** (`{item['feature']}` = `{item['feature_value']:.3g}`, "
                    f"SHAP `{item['shap_value']:+.4f}`)"
                )
        else:
            st.write("No prominent positive phishing SHAP contributors.")

    with col_neg:
        st.markdown("#### 🔻 Legitimate Indicators (Decrease Risk)")
        legit_inds = result.get("legitimate_indicators", [])
        if legit_inds:
            for item in legit_inds:
                st.markdown(
                    f"- **{item['description']}** (`{item['feature']}` = `{item['feature_value']:.3g}`, "
                    f"SHAP `{item['shap_value']:+.4f}`)"
                )
        else:
            st.write("No prominent legitimate SHAP contributors.")

    top_feats = result.get("top_features", [])
    if top_feats and result.get("has_shap"):
        df_shap = pd.DataFrame(top_feats)
        df_shap["Impact"] = np.where(df_shap["shap_value"] >= 0, "Increases Phishing Risk", "Decreases Phishing Risk")
        fig = px.bar(
            df_shap,
            x="shap_value",
            y="feature",
            color="Impact",
            orientation="h",
            hover_data=["feature_value", "description"],
            color_discrete_map={
                "Increases Phishing Risk": "#dc3545",
                "Decreases Phishing Risk": "#2e7d32",
            },
            labels={"shap_value": "SHAP Impact (log-odds / prob contribution)", "feature": "URL Feature"},
            title="Top Contributing URL Features (SHAP Values)",
        )
        fig.update_layout(height=420, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)


def display_feature_analysis(result: dict):
    """Display parsed URL diagnostics and all 67 extracted features."""
    st.markdown("### 🔍 Extracted URL Features & Diagnostics")
    diag = result.get("diagnostics", {})
    feats = result["features"]

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Hostname", diag.get("hostname") or "N/A")
    d2.metric("Registrable Domain", diag.get("registrable_domain") or "N/A")
    d3.metric("Suspicious Keywords", int(feats.get("suspicious_keyword_count", 0)))
    d4.metric("Brands Mentioned", int(feats.get("brand_mention_count", 0)))

    if diag.get("detected_brands"):
        st.write("**Detected Brand Tokens:**", ", ".join(diag["detected_brands"]),
                 f"(Official domain match: {'Yes' if diag.get('is_official_brand_domain') else 'No'})")
    if diag.get("matched_keywords"):
        st.write("**Matched Suspicious Keywords:**", ", ".join(diag["matched_keywords"]))

    with st.expander("📋 View All Extracted Numeric Features"):
        features_df = pd.DataFrame([
            {"Feature": k, "Value": float(v)} for k, v in feats.items()
        ])
        col1, col2 = st.columns(2)
        mid = len(features_df) // 2
        with col1:
            st.dataframe(features_df.iloc[:mid], use_container_width=True, height=400)
        with col2:
            st.dataframe(features_df.iloc[mid:], use_container_width=True, height=400)


def display_safety_tips():
    """Display phishing awareness and safety tips."""
    st.markdown("### 🛡️ Phishing Safety Best Practices")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        #### ⚠️ Common Warning Signs
        - Brand names placed in subdomains (e.g., `paypal-login.example.com`)
        - Misleading `@` userinfo syntax or punycode (`xn--`) lookalike domains
        - Urgent threats, account suspension alerts, or unexpected prize claims
        - Unencrypted `http://` login or payment forms
        - Raw IP addresses or URL shorteners hiding the destination
        """)
    with col2:
        st.markdown("""
        #### ✅ Defensive Habits
        - Navigate to sensitive accounts via bookmarks rather than email/SMS links
        - Inspect the registrable domain (just before `.com` / `.co.uk`, etc.)
        - Use hardware-backed MFA/passkeys and a password manager (won't autofill on spoofed domains)
        - Never rely solely on any automated URL classifier to certify a site as safe
        """)


def display_model_info(config: dict, selected_slug: str):
    """Display verified test-set metrics from models/improved/training_config_improved.json."""
    st.markdown("### 🤖 Improved Model Evaluation (Held-Out Leakage-Free Test Set)")

    test_metrics = config.get("test_metrics", {})
    if test_metrics:
        rows = []
        for model_name, m in test_metrics.items():
            rows.append({
                "Model": model_name,
                "Threshold": m["Threshold"],
                "Accuracy": f"{m['Accuracy']*100:.2f}%",
                "Precision": f"{m['Precision']*100:.2f}%",
                "Recall": f"{m['Recall']*100:.2f}%",
                "F1-Score": f"{m['F1_Score']:.4f}",
                "ROC-AUC": f"{m['ROC_AUC']:.4f}",
                "PR-AUC": f"{m['PR_AUC']:.4f}",
                "FNR": f"{m['FNR']*100:.2f}%",
                "FPR": f"{m['FPR']*100:.2f}%",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    stats = config.get("dataset_stats", {})
    if stats:
        st.markdown("### 📈 Leakage-Free Dataset Split Summary")
        st.markdown(f"""
        - **Source Dataset**: PhiUSIIL Phishing URL Dataset (original file preserved read-only)
        - **Canonical Target Encoding**: `0 = Legitimate`, `1 = Phishing` (verified via `model.classes_`)
        - **Deduplicated Unique URLs**: {stats.get('total_deduplicated_urls', 0):,}
        - **Unique Hostname Groups**: {stats.get('unique_hosts', 0):,} (zero URL or hostname overlap across splits)
        - **Train / Validation / Test**: {stats.get('train_size', 0):,} / {stats.get('val_size', 0):,} / {stats.get('test_size', 0):,}
        - **Extracted Features**: {config.get('feature_count', 67)} strictly numeric URL-only features
        """)


def main():
    st.markdown("""
    <div class="app-hero">
        <div class="hero-brand">
            <div class="hero-icon">🛡️</div>
            <div>
                <h1 class="hero-title">PhishGuard AI</h1>
                <p class="hero-subtitle">Explainable URL risk analysis · no site visits</p>
            </div>
        </div>
        <div class="hero-badge">PRIVATE BY DEFAULT · REPUTATION CHECK OPTIONAL</div>
    </div>
    """, unsafe_allow_html=True)

    config = load_training_config()

    with st.sidebar:
        st.markdown("## ⚙️ Model Selection")
        selected_label = st.selectbox("Choose improved model:", list(MODEL_CHOICES.keys()), index=0)
        selected_slug = MODEL_CHOICES[selected_label]

        with st.spinner("Loading model & SHAP explainer..."):
            explainer = load_explainer(selected_slug)

        st.markdown("---")
        st.markdown("## 📊 Active Model Config")
        st.markdown(f"**Model**: `{explainer.model_type}`")
        st.markdown(f"**Classes**: `{explainer.model_classes}` (`0=Legit, 1=Phish`)")
        st.markdown(f"**Threshold**: `{explainer.default_threshold:.2f}`")
        st.markdown(f"**Features**: `{len(explainer.feature_columns)}`")
        st.markdown(f"**SHAP Active**: `{'Yes' if explainer.has_shap else 'No'}`")

        st.markdown("---")
        st.caption(
            "Static URL analysis never fetches or visits the target site. "
            "No ML model can guarantee a website is safe."
        )

    tab1, tab2, tab3 = st.tabs(["🔍 URL Scanner", "📚 Safety Guide", "📊 Model Details"])

    with tab1:
        st.markdown("## Analyze a URL")
        st.markdown("Enter a URL below to inspect phishing risk and SHAP feature explanations without visiting the site.")

        if "url_input" not in st.session_state:
            st.session_state["url_input"] = ""

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            if st.button("Example: Google"):
                st.session_state["url_input"] = "https://www.google.com"
        with c2:
            if st.button("Example: PayPal Spoof"):
                st.session_state["url_input"] = "http://paypal-secure-login.example.com"
        with c3:
            if st.button("Example: Prize Scam"):
                st.session_state["url_input"] = "http://free-prize-claim.example.com"
        with c4:
            if st.button("Example: IP Login"):
                st.session_state["url_input"] = "http://192.168.1.1/admin/login.php"

        url_input = st.text_input(
            "Enter URL to analyze:",
            key="url_input",
            placeholder="https://example.com",
            help="Enter a URL string. Static analysis is local; any external lookup is separately opt-in.",
        )
        check_reputation = st.checkbox(
            "Also check domain reputation with VirusTotal",
            value=False,
            help="Opt-in: sends only the parsed hostname (not the URL path or query) to VirusTotal.",
        )
        st.caption(
            "VirusTotal lookup is optional and disabled by default. Configure PHISHGUARD_VT_API_KEY "
            "in your local environment to enable it."
        )

        if st.button("🔍 Analyze URL", type="primary", use_container_width=True):
            if not url_input or not url_input.strip():
                st.warning("⚠️ Please enter a URL to analyze.")
            else:
                with st.spinner("Extracting features and computing SHAP explanations..."):
                    result = explainer.explain_prediction(url_input.strip(), top_features=12)
                if check_reputation:
                    hostname = result["diagnostics"].get("hostname", "")
                    try:
                        result["reputation"] = lookup_virustotal_domain(hostname)
                    except ReputationLookupError as error:
                        result["reputation"] = {"status": "error", "message": str(error)}

                display_prediction_result(result)
                st.markdown("---")
                display_explainable_ai(result)
                st.markdown("---")
                display_feature_analysis(result)

        st.markdown("---")
        st.warning(
            "**⚠️ Security Disclaimer**: PhishGuard AI provides probabilistic risk indicators based solely "
            "on static URL structure. A low phishing score does **not** guarantee a website is legitimate or safe, "
            "especially for newly registered domains, compromised legitimate hosts, or URLs with complex paths."
        )

    with tab2:
        display_safety_tips()

    with tab3:
        display_model_info(config, selected_slug)


if __name__ == "__main__":
    main()
