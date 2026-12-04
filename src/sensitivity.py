"""Read-only feature sensitivity and held-out reliability analysis."""

from typing import Any, Dict, Iterable, List, Tuple, Union

import numpy as np
import pandas as pd


CONFIDENCE_BANDS = (
    (0.00, 0.50, "0-50%"),
    (0.50, 0.60, "50-60%"),
    (0.60, 0.70, "60-70%"),
    (0.70, 0.80, "70-80%"),
    (0.80, 0.90, "80-90%"),
    (0.90, 1.01, "90-100%"),
)


def _phishing_probabilities(explainer: Any, features: pd.DataFrame) -> np.ndarray:
    classes = list(explainer.model.classes_)
    if explainer.phishing_label not in classes:
        raise ValueError(
            f"Phishing label {explainer.phishing_label} is absent from model.classes_={classes}"
        )
    probabilities = explainer.model.predict_proba(features)
    return np.asarray(probabilities[:, classes.index(explainer.phishing_label)], dtype=float)


def _batch_shap_values(
    explainer: Any,
    features: pd.DataFrame,
    *,
    approximate_tree_values: bool = False,
) -> np.ndarray:
    """Return SHAP values aligned to rows/features and the phishing class."""
    if not explainer.has_shap or explainer.explainer is None:
        raise RuntimeError("SHAP attributions are unavailable for this model.")

    model_input = features
    if hasattr(explainer.model, "named_steps") and "scaler" in explainer.model.named_steps:
        model_input = explainer.model.named_steps["scaler"].transform(features)

    kwargs = {}
    if approximate_tree_values and hasattr(explainer.model, "feature_importances_"):
        kwargs["approximate"] = True
    raw_values = explainer.explainer.shap_values(model_input, **kwargs)

    if isinstance(raw_values, list):
        if explainer.phishing_class_idx >= len(raw_values):
            raise ValueError("SHAP output does not include the phishing class.")
        values = np.asarray(raw_values[explainer.phishing_class_idx], dtype=float)
    else:
        values = np.asarray(raw_values, dtype=float)
        if values.ndim == 3:
            values = values[:, :, explainer.phishing_class_idx]
        elif values.ndim == 1 and len(features) == 1:
            values = values.reshape(1, -1)

    expected_shape = (len(features), len(explainer.feature_columns))
    if values.shape != expected_shape:
        raise ValueError(
            f"Expected SHAP values shaped {expected_shape}, got {values.shape}."
        )
    return values


def analyze_feature_sensitivity(
    explainer: Any,
    url: str,
    *,
    top_features: int = 10,
    relative_step: float = 0.10,
) -> Dict[str, Any]:
    """Measure probability movement from numeric-only feature perturbations."""
    if top_features < 1:
        raise ValueError("top_features must be at least 1.")
    if not 0 < relative_step <= 0.5:
        raise ValueError("relative_step must be greater than 0 and at most 0.5.")

    explanation = explainer.explain_prediction(url, top_features=top_features)
    if not explanation.get("has_shap"):
        raise RuntimeError("SHAP attributions are unavailable for this model.")

    columns = list(explainer.feature_columns)
    feature_row = pd.DataFrame(
        [[float(explanation["features"].get(name, 0.0)) for name in columns]],
        columns=columns,
    )
    baseline_probability = float(explanation["probability_phishing"])
    threshold = float(explanation["threshold"])
    baseline_is_phishing = baseline_probability >= threshold
    sensitivity_rows: List[Dict[str, Any]] = []

    seen = set()
    for contribution in explanation.get("top_features", []):
        feature = contribution.get("feature")
        if feature not in columns or feature in seen:
            continue
        seen.add(feature)

        original_value = float(feature_row.iloc[0][feature])
        delta = abs(original_value) * relative_step
        low_value = original_value - delta
        high_value = original_value + delta
        probabilities = []
        for value in (low_value, high_value):
            nudged_features = feature_row.copy()
            nudged_features.at[0, feature] = value
            probabilities.append(float(_phishing_probabilities(explainer, nudged_features)[0]))

        low_probability, high_probability = probabilities
        largest_change = max(
            abs(low_probability - baseline_probability),
            abs(high_probability - baseline_probability),
        )
        fragile = any(
            (probability >= threshold) != baseline_is_phishing
            for probability in probabilities
        )
        sensitivity_rows.append({
            "feature": feature,
            "description": contribution.get("description", feature),
            "shap_value": float(contribution.get("shap_value", 0.0)),
            "feature_value": original_value,
            "feature_value_delta": delta,
            "feature_value_minus": low_value,
            "feature_value_plus": high_value,
            "probability_phishing_minus": low_probability,
            "probability_phishing_plus": high_probability,
            "probability_delta_minus": low_probability - baseline_probability,
            "probability_delta_plus": high_probability - baseline_probability,
            "max_probability_delta": largest_change,
            "stability_score": max(0.0, 1.0 - largest_change),
            "fragile": fragile,
        })

    fragile_features = [
        row["description"] for row in sensitivity_rows if row["fragile"]
    ]
    if fragile_features:
        feature_names = ", ".join(fragile_features)
        caveat = (
            f"This verdict is sensitive to small numeric changes in {feature_names}; "
            "treat the probability as a range, not a precise number."
        )
    else:
        caveat = (
            "No tested top-feature perturbation crossed the model threshold. "
            "This does not prove that the URL is safe."
        )

    probabilities = [baseline_probability]
    for row in sensitivity_rows:
        probabilities.extend((
            row["probability_phishing_minus"],
            row["probability_phishing_plus"],
        ))

    return {
        "url": url,
        "model": explainer.model_type,
        "prediction_label": explanation.get("model_prediction_label"),
        "probability_phishing": baseline_probability,
        "probability_range": [min(probabilities), max(probabilities)],
        "threshold": threshold,
        "relative_step": relative_step,
        "fragile": bool(fragile_features),
        "fragile_features": fragile_features,
        "confidence_caveat": caveat,
        "features": sensitivity_rows,
        "method": (
            "Each top SHAP feature was nudged numerically by plus or minus "
            f"{relative_step:.0%}; all other feature values were held constant. "
            "No URL text was changed."
        ),
    }


def evaluate_model_reliability(
    explainers: Iterable[Any],
    X_test: pd.DataFrame,
    y_test: Iterable[int],
    *,
    urls: Iterable[str] = (),
    include_details: bool = False,
    top_features: int = 10,
    relative_step: float = 0.10,
    batch_size: int = 256,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Sweep confidence and numeric-feature fragility on a fixed labeled test set."""
    if top_features < 1 or batch_size < 1:
        raise ValueError("top_features and batch_size must be at least 1.")
    if not 0 < relative_step <= 0.5:
        raise ValueError("relative_step must be greater than 0 and at most 0.5.")

    labels = np.asarray(list(y_test), dtype=int)
    if len(labels) != len(X_test):
        raise ValueError("X_test and y_test must contain the same number of rows.")
    test_urls = list(urls)
    if include_details and len(test_urls) != len(X_test):
        raise ValueError("Provide one original TEST-split URL for each feature row.")

    output_rows = []
    detail_rows = []
    for explainer in explainers:
        columns = list(explainer.feature_columns)
        test_features = X_test.loc[:, columns].reset_index(drop=True)
        probabilities = _phishing_probabilities(explainer, test_features)
        threshold = float(explainer.default_threshold)
        phishing_label = explainer.phishing_label
        legitimate_label = explainer.legitimate_label
        predictions = np.where(
            probabilities >= threshold, phishing_label, legitimate_label
        )
        confidence = np.where(
            predictions == phishing_label,
            probabilities,
            1.0 - probabilities,
        )
        correct = predictions == labels
        band_labels = np.empty(len(confidence), dtype=object)
        for low, high, band_name in CONFIDENCE_BANDS:
            in_band = (confidence >= low) & (confidence < high)
            if high > 1.0:
                in_band = (confidence >= low) & (confidence <= 1.0)
            band_labels[in_band] = band_name

        if include_details:
            for index, url in enumerate(test_urls):
                detail_rows.append({
                    "model": str(explainer.model_type),
                    "url": str(url),
                    "true_label": (
                        "Phishing" if labels[index] == phishing_label else "Legitimate"
                    ),
                    "predicted_probability": float(confidence[index]),
                    "confidence_band": str(band_labels[index]),
                })

        fragile = np.zeros(len(test_features), dtype=bool)
        feature_count = len(columns)
        selected_count = min(top_features, feature_count)
        for start in range(0, len(test_features), batch_size):
            end = min(start + batch_size, len(test_features))
            batch = test_features.iloc[start:end]
            shap_values = _batch_shap_values(
                explainer,
                batch,
                approximate_tree_values=True,
            )
            indices = np.argsort(np.abs(shap_values), axis=1)[:, -selected_count:]
            base_values = batch.to_numpy(dtype=float)
            row_indices = np.repeat(np.arange(len(batch)), selected_count)
            feature_indices = indices.reshape(-1)
            selected_values = base_values[row_indices, feature_indices]
            deltas = np.abs(selected_values) * relative_step
            candidate_values = np.repeat(base_values, selected_count * 2, axis=0)
            candidate_feature_indices = np.repeat(feature_indices, 2)
            candidate_values_to_test = np.column_stack(
                (selected_values - deltas, selected_values + deltas)
            ).reshape(-1)
            candidate_values[
                np.arange(len(candidate_values)),
                candidate_feature_indices,
            ] = candidate_values_to_test
            perturbed = pd.DataFrame(candidate_values, columns=columns)
            perturbed_probabilities = _phishing_probabilities(
                explainer, perturbed
            ).reshape(len(batch), selected_count, 2)
            base_is_phishing = probabilities[start:end] >= threshold
            batch_fragile = np.any(
                (perturbed_probabilities >= threshold)
                != base_is_phishing[:, None, None],
                axis=(1, 2),
            )
            fragile[start:end] = batch_fragile

        legit_mask = labels == legitimate_label
        phish_mask = labels == phishing_label
        legit_count = int(np.sum(legit_mask))
        phish_count = int(np.sum(phish_mask))
        fragile_legit_count = int(np.sum(fragile & legit_mask))
        fragile_phish_count = int(np.sum(fragile & phish_mask))
        model_name = str(explainer.model_type)

        for low, high, band_name in CONFIDENCE_BANDS:
            in_band = (confidence >= low) & (confidence < high)
            if high > 1.0:
                in_band = (confidence >= low) & (confidence <= 1.0)
            count = int(np.sum(in_band))
            output_rows.append({
                "model": model_name,
                "confidence_band": band_name,
                "test_count": count,
                "accuracy": float(np.mean(correct[in_band])) if count else np.nan,
                "mean_confidence": float(np.mean(confidence[in_band])) if count else np.nan,
                "fragile_count_legitimate": fragile_legit_count,
                "test_count_legitimate": legit_count,
                "fragile_rate_legitimate": (
                    fragile_legit_count / legit_count if legit_count else np.nan
                ),
                "fragile_count_phishing": fragile_phish_count,
                "test_count_phishing": phish_count,
                "fragile_rate_phishing": (
                    fragile_phish_count / phish_count if phish_count else np.nan
                ),
                "fragile_definition": (
                    f"Any of the top {selected_count} per-URL SHAP features "
                    f"(approximate Tree SHAP for tree models) changes the threshold "
                    f"decision after a numeric +/-{relative_step:.0%} nudge."
                ),
            })

    aggregate = pd.DataFrame(output_rows)
    if include_details:
        details = pd.DataFrame(
            detail_rows,
            columns=[
                "model",
                "url",
                "true_label",
                "predicted_probability",
                "confidence_band",
            ],
        )
        return aggregate, details
    return aggregate
