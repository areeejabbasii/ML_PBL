"""Evaluate confidence calibration and numeric-feature fragility on the held-out test split."""

import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from feature_extraction import normalize_url  # noqa: E402
from improved_feature_extraction import (  # noqa: E402
    extract_enhanced_url_features,
    get_enhanced_feature_names,
)
from improved_model_training import create_leakage_free_splits  # noqa: E402
from shap_explanations import PhishGuardExplainer  # noqa: E402
from sensitivity import evaluate_model_reliability  # noqa: E402


MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def _plot_reliability(report, output_path: Path) -> None:
    bands = ["0-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    colors = {
        "logistic_regression": "#9a6200",
        "random_forest": "#2446d6",
        "xgboost": "#1b7a4b",
    }
    fig, axis = plt.subplots(figsize=(9, 5.5))
    for model, label in MODEL_LABELS.items():
        rows = report[report["model"] == model].set_index("confidence_band")
        values = [rows.loc[band, "accuracy"] if band in rows.index else np.nan for band in bands]
        axis.plot(
            range(len(bands)),
            np.asarray(values, dtype=float) * 100,
            marker="o",
            linewidth=2,
            label=label,
            color=colors[model],
        )

    axis.set_xticks(range(len(bands)), bands)
    axis.set_ylim(50, 101)
    axis.set_ylabel("Accuracy within confidence band (%)")
    axis.set_xlabel("Predicted confidence")
    axis.set_title("Held-out test reliability by model confidence")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    config_path = ROOT / "models" / "improved" / "training_config_improved.json"
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    source = pd.read_csv(
        ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv",
        usecols=["URL", "IsHTTPS", "label"],
    )
    source["y"] = (source["label"] == 0).astype(int)
    https_legit = source.loc[source["y"] == 0, "IsHTTPS"].mean()
    https_phish = source.loc[source["y"] == 1, "IsHTTPS"].mean()
    if https_legit <= 0.99 or https_phish >= 0.60:
        raise RuntimeError("Source dataset label semantics do not match the saved training pipeline.")

    source["url_norm"] = source["URL"].astype(str).str.strip().str.lower()
    clean = source.drop_duplicates(subset=["url_norm"], keep="first").reset_index(drop=True)
    clean["host_group"] = clean["url_norm"].apply(
        lambda value: (urlparse(normalize_url(value)).hostname or value).lower()
    )
    metadata = clean[["URL", "url_norm", "host_group", "y"]]
    labels = clean["y"].reset_index(drop=True)
    split_placeholder = pd.DataFrame({"_split_placeholder": np.zeros(len(clean))})
    _, _, _, _, _, y_test, _, _, test_metadata = create_leakage_free_splits(
        split_placeholder, labels, metadata
    )

    expected_dataset_size = int(config["dataset_stats"]["total_deduplicated_urls"])
    expected_host_count = int(config["dataset_stats"]["unique_hosts"])
    if len(clean) != expected_dataset_size or clean["host_group"].nunique() != expected_host_count:
        raise RuntimeError("Source dataset no longer matches the saved training metadata; refusing to report.")
    expected_test_size = int(config["dataset_stats"]["test_size"])
    if len(test_metadata) != expected_test_size:
        raise RuntimeError(
            "Recreated test split size does not match the saved training metadata "
            f"({len(test_metadata)} != {expected_test_size}); refusing to report."
        )

    test_urls = test_metadata["URL"].astype(str).tolist()
    feature_names = get_enhanced_feature_names()
    X_test = pd.DataFrame(
        [extract_enhanced_url_features(url) for url in test_urls],
        columns=feature_names,
    )
    improved_dir = ROOT / "models" / "improved"
    feature_path = improved_dir / "feature_columns_improved.json"
    explainers = [
        PhishGuardExplainer(
            model_path=str(improved_dir / f"{model}_improved.pkl"),
            features_path=str(feature_path),
            config_path=str(config_path),
            model_type=model,
        )
        for model in MODEL_LABELS
    ]
    report, details = evaluate_model_reliability(
        explainers,
        X_test,
        y_test,
        urls=test_urls,
        include_details=True,
    )
    report.insert(1, "model_label", report["model"].map(MODEL_LABELS))

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "reliability_by_confidence.csv"
    detail_path = reports_dir / "reliability_detail.csv"
    chart_path = reports_dir / "reliability_chart.png"
    report.to_csv(csv_path, index=False)
    details.to_csv(detail_path, index=False)
    _plot_reliability(report, chart_path)

    print(f"Held-out test URLs evaluated: {len(test_metadata):,}")
    print(report[
        [
            "model_label",
            "confidence_band",
            "test_count",
            "accuracy",
            "fragile_rate_legitimate",
            "fragile_rate_phishing",
        ]
    ].to_string(index=False))
    print(f"Saved {csv_path}")
    print(f"Saved {detail_path} ({len(details):,} model-URL records)")
    print(f"Saved {chart_path}")


if __name__ == "__main__":
    main()
