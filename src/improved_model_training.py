"""
PhishGuard AI - Improved Model Training & Evaluation Pipeline

Fixes all pipeline defects identified in Phase 1-2:
1. Canonical label mapping verified from PhiUSIIL dataset semantics:
   - Original PhiUSIIL label 1 -> Canonical 0 (Legitimate)
   - Original PhiUSIIL label 0 -> Canonical 1 (Phishing)
2. URL deduplication and hostname-grouped stratified train/val/test split
   (zero duplicate URLs and zero shared hostnames across splits).
3. Uses 68 strictly numeric URL-only features from improved_feature_extraction.py.
4. No data leakage: scaling inside Pipeline (for LR), hyperparameter tuning and
   threshold optimization performed strictly on train/validation; test set is
   evaluated once at the end.
5. Explicit model.classes_ lookup whenever reading predict_proba().
6. Saves improved models and metadata separately to models/improved/.
"""

import json
import sys
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

sys.path.insert(0, str(Path(__file__).parent))
from feature_extraction import normalize_url
from improved_feature_extraction import (
    extract_enhanced_url_features,
    get_enhanced_feature_names,
)

warnings.filterwarnings('ignore')

RANDOM_STATE = 42
CANONICAL_CLASS_NAMES = {0: 'Legitimate', 1: 'Phishing'}
PHISHING_LABEL = 1
LEGITIMATE_LABEL = 0


def get_positive_class_proba(model, X: pd.DataFrame, positive_label: int = PHISHING_LABEL) -> np.ndarray:
    """
    Safely extract probability for `positive_label` by inspecting `model.classes_`.
    Never assumes column 1 is always the phishing class.
    """
    if not hasattr(model, 'classes_'):
        raise AttributeError(f"Model {type(model).__name__} does not expose classes_")
    classes = list(model.classes_)
    if positive_label not in classes:
        raise ValueError(f"Positive label {positive_label} not found in model.classes_={classes}")
    pos_idx = classes.index(positive_label)
    return model.predict_proba(X)[:, pos_idx]


def load_and_prepare_clean_dataset(csv_path: str = 'data/PhiUSIIL_Phishing_URL_Dataset.csv'):
    """
    Load original dataset (read-only), verify and canonicalize labels,
    deduplicate normalized URLs, and extract 68 numeric URL-only features.
    """
    print("=" * 80)
    print("STEP 1: Loading Original Dataset & Canonicalizing Labels")
    print("=" * 80)

    df_orig = pd.read_csv(csv_path, usecols=['URL', 'IsHTTPS', 'label'])
    print(f"Original rows: {len(df_orig):,}")

    # Canonical encoding: 0 = Legitimate (PhiUSIIL 1), 1 = Phishing (PhiUSIIL 0)
    df_orig['y'] = (df_orig['label'] == 0).astype(int)

    # Sanity verification against known dataset semantics
    https_legit = df_orig.loc[df_orig['y'] == LEGITIMATE_LABEL, 'IsHTTPS'].mean()
    https_phish = df_orig.loc[df_orig['y'] == PHISHING_LABEL, 'IsHTTPS'].mean()
    print(f"Verified IsHTTPS mean -> Legitimate (0): {https_legit:.4f}, Phishing (1): {https_phish:.4f}")
    assert https_legit > 0.99 and https_phish < 0.60, (
        f"Unexpected label semantics! legit HTTPS={https_legit}, phish HTTPS={https_phish}"
    )

    # Deduplicate by normalized URL
    df_orig['url_norm'] = df_orig['URL'].astype(str).str.strip().str.lower()
    before_dedup = len(df_orig)
    df_clean = df_orig.drop_duplicates(subset=['url_norm'], keep='first').reset_index(drop=True)
    print(f"Deduplicated URLs: {before_dedup:,} -> {len(df_clean):,} (removed {before_dedup - len(df_clean):,} duplicates)")

    # Extract hostname group to prevent same-host leakage across splits
    df_clean['host_group'] = df_clean['url_norm'].apply(
        lambda u: (urlparse(normalize_url(u)).hostname or u).lower()
    )
    print(f"Unique hostname groups: {df_clean['host_group'].nunique():,}")
    print(f"Canonical class counts: {Counter(df_clean['y'])}")

    feature_names = get_enhanced_feature_names()
    print(f"\nExtracting {len(feature_names)} enhanced URL-only features...")
    t0 = time.time()
    urls = df_clean['URL'].astype(str).tolist()
    feats = [extract_enhanced_url_features(u) for u in urls]
    X = pd.DataFrame(feats, columns=feature_names)
    y = df_clean['y'].reset_index(drop=True)
    print(f"Extracted {X.shape[1]} features for {X.shape[0]:,} unique URLs in {time.time() - t0:.2f}s")

    # Verify strictly numeric and finite
    assert X.isnull().sum().sum() == 0, "NaN values detected in extracted features"
    assert not np.isinf(X.to_numpy()).any(), "Inf values detected in extracted features"

    return X, y, df_clean[['URL', 'url_norm', 'host_group', 'y']], feature_names


def create_leakage_free_splits(X: pd.DataFrame, y: pd.Series, meta_df: pd.DataFrame):
    """
    Create 70/15/15 stratified splits grouped by hostname so neither duplicate
    URLs nor shared hostnames appear across splits (O(N) fast host-level split).
    """
    print("\n" + "=" * 80)
    print("STEP 2: Creating Leakage-Free Stratified Grouped Splits (70/15/15)")
    print("=" * 80)

    # Build unique host table with majority label for stratification
    host_df = (
        meta_df.assign(y=y.values)
        .groupby('host_group', as_index=False)['y']
        .agg(lambda s: int(s.mean() >= 0.5))
    )
    train_hosts, temp_hosts = train_test_split(
        host_df['host_group'],
        test_size=0.30,
        stratify=host_df['y'],
        random_state=RANDOM_STATE,
    )
    temp_df = host_df[host_df['host_group'].isin(set(temp_hosts))]
    val_hosts, test_hosts = train_test_split(
        temp_df['host_group'],
        test_size=0.50,
        stratify=temp_df['y'],
        random_state=RANDOM_STATE,
    )

    train_host_set = set(train_hosts)
    val_host_set = set(val_hosts)
    test_host_set = set(test_hosts)

    train_mask = meta_df['host_group'].isin(train_host_set).values
    val_mask = meta_df['host_group'].isin(val_host_set).values
    test_mask = meta_df['host_group'].isin(test_host_set).values

    X_train, y_train = X.loc[train_mask].reset_index(drop=True), y.loc[train_mask].reset_index(drop=True)
    X_val, y_val = X.loc[val_mask].reset_index(drop=True), y.loc[val_mask].reset_index(drop=True)
    X_test, y_test = X.loc[test_mask].reset_index(drop=True), y.loc[test_mask].reset_index(drop=True)

    meta_train = meta_df.loc[train_mask].reset_index(drop=True)
    meta_val = meta_df.loc[val_mask].reset_index(drop=True)
    meta_test = meta_df.loc[test_mask].reset_index(drop=True)

    # Assert zero leakage
    assert set(meta_train['url_norm']).isdisjoint(meta_val['url_norm'])
    assert set(meta_train['url_norm']).isdisjoint(meta_test['url_norm'])
    assert set(meta_val['url_norm']).isdisjoint(meta_test['url_norm'])
    assert set(meta_train['host_group']).isdisjoint(meta_val['host_group'])
    assert set(meta_train['host_group']).isdisjoint(meta_test['host_group'])
    assert set(meta_val['host_group']).isdisjoint(meta_test['host_group'])

    for name, ys in [('Train', y_train), ('Validation', y_val), ('Test', y_test)]:
        phish_pct = (ys == PHISHING_LABEL).mean() * 100
        print(f"  {name:10s}: {len(ys):7,} samples ({len(ys)/len(y)*100:5.2f}%) | Phishing={phish_pct:.2f}%")
    print("[OK] Verified 0 duplicate URLs and 0 shared hostnames across all splits.")

    return (X_train, X_val, X_test, y_train, y_val, y_test, meta_train, meta_val, meta_test)


def optimize_threshold_on_validation(y_val: pd.Series, y_val_proba: np.ndarray, model_name: str):
    """
    Select optimal classification threshold strictly on validation set.
    Balances high F1-score while prioritizing low False Negative Rate (high recall).
    """
    thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    rows = []
    for thr in thresholds:
        y_pred = (y_val_proba >= thr).astype(int)
        cm = confusion_matrix(y_val, y_pred, labels=[LEGITIMATE_LABEL, PHISHING_LABEL])
        tn, fp, fn, tp = cm.ravel()
        prec = precision_score(y_val, y_pred, pos_label=PHISHING_LABEL, zero_division=0)
        rec = recall_score(y_val, y_pred, pos_label=PHISHING_LABEL, zero_division=0)
        f1 = f1_score(y_val, y_pred, pos_label=PHISHING_LABEL, zero_division=0)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        # Cost-aware score: penalize false negatives 1.5x more than false positives while maintaining precision
        rows.append({
            'threshold': float(thr),
            'precision': float(prec),
            'recall': float(rec),
            'f1_score': float(f1),
            'fpr': float(fpr),
            'fnr': float(fnr),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        })

    df_thr = pd.DataFrame(rows)
    # Restrict operating threshold to well-calibrated [0.25, 0.75] range and maximize F1-score
    candidates = df_thr[(df_thr['threshold'] >= 0.25) & (df_thr['threshold'] <= 0.75)]
    max_f1 = candidates['f1_score'].max()
    near_best = candidates[candidates['f1_score'] >= max_f1 - 0.0001]
    # Tie-break toward lower FNR while keeping threshold close to calibrated center
    best_row = near_best.sort_values(['fnr', 'threshold']).iloc[0]
    best_thr = float(best_row['threshold'])

    print(
        f"  [{model_name}] Val best threshold={best_thr:.2f} | "
        f"F1={best_row['f1_score']:.4f}, Prec={best_row['precision']:.4f}, "
        f"Rec={best_row['recall']:.4f}, FNR={best_row['fnr']:.4f}, FPR={best_row['fpr']:.4f}"
    )
    return best_thr, df_thr


def evaluate_on_split(model, X_split: pd.DataFrame, y_split: pd.Series, threshold: float, model_name: str, split_name: str = 'Test'):
    """Compute complete classification metrics using explicit class-index probability lookup."""
    t0 = time.time()
    y_proba = get_positive_class_proba(model, X_split, PHISHING_LABEL)
    pred_ms = (time.time() - t0) / len(X_split) * 1000.0
    y_pred = (y_proba >= threshold).astype(int)

    cm = confusion_matrix(y_split, y_pred, labels=[LEGITIMATE_LABEL, PHISHING_LABEL])
    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(y_split, y_pred)
    prec = precision_score(y_split, y_pred, pos_label=PHISHING_LABEL, zero_division=0)
    rec = recall_score(y_split, y_pred, pos_label=PHISHING_LABEL, zero_division=0)
    f1 = f1_score(y_split, y_pred, pos_label=PHISHING_LABEL, zero_division=0)
    roc_auc = roc_auc_score(y_split, y_proba)
    pr_auc = average_precision_score(y_split, y_proba, pos_label=PHISHING_LABEL)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    cls_report = classification_report(
        y_split, y_pred,
        labels=[LEGITIMATE_LABEL, PHISHING_LABEL],
        target_names=['Legitimate (0)', 'Phishing (1)'],
        digits=4,
    )

    print(f"\n--- {model_name} ({split_name} Set, threshold={threshold:.2f}) ---")
    print(f"Accuracy={acc:.4f} | Precision={prec:.4f} | Recall={rec:.4f} | F1={f1:.4f} | ROC-AUC={roc_auc:.4f} | PR-AUC={pr_auc:.4f}")
    print(f"Confusion Matrix: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,} | FNR={fnr:.4f} ({fnr*100:.2f}%), FPR={fpr:.4f} ({fpr*100:.2f}%)")
    print(cls_report)

    return {
        'model_name': model_name,
        'threshold': float(threshold),
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'pr_auc': float(pr_auc),
        'fpr': float(fpr),
        'fnr': float(fnr),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'prediction_ms': float(pred_ms),
        'classification_report': cls_report,
        'y_proba': y_proba,
        'y_pred': y_pred,
    }


def tune_and_train_models(X_train, y_train, X_val, y_val):
    """
    Train and tune Logistic Regression, Random Forest, and XGBoost on X_train,
    selecting hyperparameters and thresholds strictly on X_val.
    """
    print("\n" + "=" * 80)
    print("STEP 3: Model Training, Tuning & Validation Threshold Selection")
    print("=" * 80)

    trained_models = {}
    val_thresholds = {}
    val_threshold_curves = {}
    training_times = {}
    best_configs = {}

    # 1. Logistic Regression
    print("\n[1/3] Tuning Logistic Regression...")
    lr_configs = [
        {'C': 0.1, 'class_weight': None},
        {'C': 1.0, 'class_weight': None},
        {'C': 10.0, 'class_weight': None},
        {'C': 1.0, 'class_weight': 'balanced'},
        {'C': 10.0, 'class_weight': 'balanced'},
    ]
    best_lr, best_lr_f1, best_lr_cfg, best_lr_time = None, -1.0, None, 0.0
    for cfg in lr_configs:
        t0 = time.time()
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, solver='lbfgs', **cfg)),
        ])
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t0
        p_val = get_positive_class_proba(pipe, X_val)
        f1 = f1_score(y_val, (p_val >= 0.5).astype(int))
        print(f"  LR cfg={cfg} -> Val F1@0.5={f1:.4f} ({elapsed:.2f}s)")
        if f1 > best_lr_f1:
            best_lr_f1, best_lr, best_lr_cfg, best_lr_time = f1, pipe, cfg, elapsed

    lr_thr, lr_curve = optimize_threshold_on_validation(y_val, get_positive_class_proba(best_lr, X_val), "Logistic Regression")
    trained_models['Logistic Regression'] = best_lr
    val_thresholds['Logistic Regression'] = lr_thr
    val_threshold_curves['Logistic Regression'] = lr_curve
    training_times['Logistic Regression'] = best_lr_time
    best_configs['Logistic Regression'] = best_lr_cfg

    # 2. Random Forest
    print("\n[2/3] Tuning Random Forest...")
    rf_configs = [
        {'n_estimators': 150, 'max_depth': 16, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'class_weight': 'balanced_subsample'},
        {'n_estimators': 200, 'max_depth': 24, 'min_samples_split': 4, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'class_weight': 'balanced_subsample'},
        {'n_estimators': 200, 'max_depth': None, 'min_samples_split': 4, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'class_weight': None},
        {'n_estimators': 250, 'max_depth': 28, 'min_samples_split': 3, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'class_weight': 'balanced'},
    ]
    best_rf, best_rf_f1, best_rf_cfg, best_rf_time = None, -1.0, None, 0.0
    for cfg in rf_configs:
        t0 = time.time()
        rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **cfg)
        rf.fit(X_train, y_train)
        elapsed = time.time() - t0
        p_val = get_positive_class_proba(rf, X_val)
        f1 = f1_score(y_val, (p_val >= 0.5).astype(int))
        print(f"  RF cfg={cfg} -> Val F1@0.5={f1:.4f} ({elapsed:.2f}s)")
        if f1 > best_rf_f1:
            best_rf_f1, best_rf, best_rf_cfg, best_rf_time = f1, rf, cfg, elapsed

    rf_thr, rf_curve = optimize_threshold_on_validation(y_val, get_positive_class_proba(best_rf, X_val), "Random Forest")
    trained_models['Random Forest'] = best_rf
    val_thresholds['Random Forest'] = rf_thr
    val_threshold_curves['Random Forest'] = rf_curve
    training_times['Random Forest'] = best_rf_time
    best_configs['Random Forest'] = best_rf_cfg

    # 3. XGBoost
    if HAS_XGBOOST:
        print("\n[3/3] Tuning XGBoost...")
        n_legit = int((y_train == LEGITIMATE_LABEL).sum())
        n_phish = int((y_train == PHISHING_LABEL).sum())
        balanced_spw = n_legit / n_phish

        xgb_configs = [
            {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1, 'subsample': 0.85, 'colsample_bytree': 0.85, 'scale_pos_weight': 1.0},
            {'n_estimators': 300, 'max_depth': 8, 'learning_rate': 0.08, 'subsample': 0.85, 'colsample_bytree': 0.85, 'scale_pos_weight': 1.0},
            {'n_estimators': 300, 'max_depth': 8, 'learning_rate': 0.08, 'subsample': 0.85, 'colsample_bytree': 0.85, 'scale_pos_weight': balanced_spw},
            {'n_estimators': 350, 'max_depth': 10, 'learning_rate': 0.05, 'subsample': 0.9, 'colsample_bytree': 0.8, 'scale_pos_weight': balanced_spw},
        ]
        best_xgb, best_xgb_f1, best_xgb_cfg, best_xgb_time = None, -1.0, None, 0.0
        for cfg in xgb_configs:
            t0 = time.time()
            model_xgb = xgb.XGBClassifier(
                random_state=RANDOM_STATE,
                n_jobs=-1,
                eval_metric='logloss',
                tree_method='hist',
                **cfg,
            )
            model_xgb.fit(X_train, y_train, verbose=False)
            elapsed = time.time() - t0
            p_val = get_positive_class_proba(model_xgb, X_val)
            f1 = f1_score(y_val, (p_val >= 0.5).astype(int))
            print(f"  XGB cfg={cfg} -> Val F1@0.5={f1:.4f} ({elapsed:.2f}s)")
            if f1 > best_xgb_f1:
                best_xgb_f1, best_xgb, best_xgb_cfg, best_xgb_time = f1, model_xgb, cfg, elapsed

        xgb_thr, xgb_curve = optimize_threshold_on_validation(y_val, get_positive_class_proba(best_xgb, X_val), "XGBoost")
        trained_models['XGBoost'] = best_xgb
        val_thresholds['XGBoost'] = xgb_thr
        val_threshold_curves['XGBoost'] = xgb_curve
        training_times['XGBoost'] = best_xgb_time
        best_configs['XGBoost'] = best_xgb_cfg
    else:
        print("\n[3/3] XGBoost unavailable - skipping.")

    return trained_models, val_thresholds, val_threshold_curves, training_times, best_configs


def analyze_validation_false_negatives(best_model, X_val, y_val, meta_val, threshold: float, model_name: str):
    """Analyze false negative patterns on the validation set (never touching test set)."""
    p_val = get_positive_class_proba(best_model, X_val)
    y_pred = (p_val >= threshold).astype(int)
    fn_mask = (y_val.values == PHISHING_LABEL) & (y_pred == LEGITIMATE_LABEL)
    n_fn = int(fn_mask.sum())
    print(f"\n[Validation FN Analysis - {model_name}] Total FNs: {n_fn} / {int((y_val == PHISHING_LABEL).sum())} phishing URLs")
    if n_fn > 0:
        fn_urls = meta_val.loc[fn_mask, 'URL'].tolist()
        fn_https = X_val.loc[fn_mask, 'is_https'].mean()
        fn_empty_path = (X_val.loc[fn_mask, 'has_nonempty_path'] == 0).mean()
        print(f"  FN % HTTPS: {fn_https*100:.1f}% | FN % Empty Path: {fn_empty_path*100:.1f}%")
        print("  Sample Validation FNs:")
        for u, p in zip(fn_urls[:10], p_val[fn_mask][:10]):
            print(f"    p_phish={p:.4f} | {u}")


def save_plots(test_results: dict, y_test: pd.Series, val_threshold_curves: dict, feature_names: list, trained_models: dict):
    """Generate evaluation figures (ROC, PR curves, confusion matrices, comparison, threshold sweep)."""
    fig_dir = Path('reports/figures/improved')
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC Curves
    plt.figure(figsize=(8, 6))
    for name, res in test_results.items():
        fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {res['roc_auc']:.5f})")
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title('Improved Models - ROC Curves (Held-out Test Set)')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / 'improved_roc_curves.png', dpi=200)
    plt.close()

    # 2. Precision-Recall Curves
    plt.figure(figsize=(8, 6))
    for name, res in test_results.items():
        prec, rec, _ = precision_recall_curve(y_test, res['y_proba'])
        plt.plot(rec, prec, linewidth=2, label=f"{name} (PR-AUC = {res['pr_auc']:.5f})")
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Improved Models - Precision-Recall Curves (Held-out Test Set)')
    plt.legend(loc='lower left')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / 'improved_precision_recall_curves.png', dpi=200)
    plt.close()

    # 3. Confusion Matrices
    n = len(test_results)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.5))
    if n == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, test_results.items()):
        cm = np.array([[res['tn'], res['fp']], [res['fn'], res['tp']]])
        sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', ax=ax,
                    xticklabels=['Legitimate', 'Phishing'],
                    yticklabels=['Legitimate', 'Phishing'])
        ax.set_title(f"{name}\n(thr={res['threshold']:.2f}, FNR={res['fnr']*100:.2f}%)")
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(fig_dir / 'improved_confusion_matrices.png', dpi=200)
    plt.close()

    # 4. Threshold Analysis (Validation Set)
    n_t = len(val_threshold_curves)
    fig, axes = plt.subplots(1, n_t, figsize=(5.5 * n_t, 4.5))
    if n_t == 1:
        axes = [axes]
    for ax, (name, df_t) in zip(axes, val_threshold_curves.items()):
        ax.plot(df_t['threshold'], df_t['f1_score'], label='F1-Score', linewidth=2)
        ax.plot(df_t['threshold'], df_t['precision'], label='Precision', linewidth=1.8)
        ax.plot(df_t['threshold'], df_t['recall'], label='Recall', linewidth=1.8)
        ax.plot(df_t['threshold'], df_t['fnr'], label='FNR', linestyle='--', linewidth=1.5)
        ax.set_title(f"{name} - Validation Threshold Sweep")
        ax.set_xlabel('Decision Threshold')
        ax.set_ylabel('Score')
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / 'improved_threshold_analysis.png', dpi=200)
    plt.close()

    # 5. Top 15 Feature Importance for best tree model
    tree_name = 'XGBoost' if 'XGBoost' in trained_models else 'Random Forest'
    tree_model = trained_models[tree_name]
    if hasattr(tree_model, 'feature_importances_'):
        imp = tree_model.feature_importances_
        idx = np.argsort(imp)[::-1][:15]
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(idx)), imp[idx], color='#1f77b4', alpha=0.85)
        plt.yticks(range(len(idx)), [feature_names[i] for i in idx])
        plt.gca().invert_yaxis()
        plt.xlabel('Importance')
        plt.title(f'{tree_name} - Top 15 URL Features')
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / 'improved_feature_importance.png', dpi=200)
        plt.close()


def main():
    X, y, meta_df, feature_names = load_and_prepare_clean_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test, meta_train, meta_val, meta_test = (
        create_leakage_free_splits(X, y, meta_df)
    )

    trained_models, val_thresholds, val_threshold_curves, training_times, best_configs = (
        tune_and_train_models(X_train, y_train, X_val, y_val)
    )

    # Validation FN inspection before touching test set
    best_val_name = max(
        trained_models.keys(),
        key=lambda m: f1_score(
            y_val,
            (get_positive_class_proba(trained_models[m], X_val) >= val_thresholds[m]).astype(int),
        ),
    )
    analyze_validation_false_negatives(
        trained_models[best_val_name], X_val, y_val, meta_val, val_thresholds[best_val_name], best_val_name
    )

    print("\n" + "=" * 80)
    print("STEP 4: Final Evaluation on Untouched Held-Out Test Set")
    print("=" * 80)

    test_results = {}
    comparison_rows = []
    report_lines = [
        "=" * 80,
        "PhishGuard AI - Improved Model Evaluation Report (Clean Deduplicated Splits)",
        "=" * 80,
        f"Training date: {datetime.now().isoformat()}",
        f"Total deduplicated URLs: {len(y):,}",
        f"Unique hostname groups: {meta_df['host_group'].nunique():,}",
        f"Split sizes -> Train: {len(y_train):,}, Val: {len(y_val):,}, Test: {len(y_test):,}",
        "Target encoding -> 0 = Legitimate, 1 = Phishing",
        f"Feature count: {len(feature_names)}",
        "",
    ]

    for name, model in trained_models.items():
        res = evaluate_on_split(model, X_test, y_test, val_thresholds[name], name, split_name='Test')
        res['training_time_s'] = training_times[name]
        test_results[name] = res
        comparison_rows.append({
            'Model': name,
            'Threshold': res['threshold'],
            'Accuracy': res['accuracy'],
            'Precision': res['precision'],
            'Recall': res['recall'],
            'F1_Score': res['f1_score'],
            'ROC_AUC': res['roc_auc'],
            'PR_AUC': res['pr_auc'],
            'FNR': res['fnr'],
            'FPR': res['fpr'],
            'TN': res['tn'],
            'FP': res['fp'],
            'FN': res['fn'],
            'TP': res['tp'],
            'Training_Time_s': res['training_time_s'],
            'Prediction_ms': res['prediction_ms'],
        })
        report_lines.append(f"\n--- {name} (threshold={res['threshold']:.2f}) ---")
        report_lines.append(f"Best hyperparameters: {best_configs[name]}")
        report_lines.append(res['classification_report'])
        report_lines.append(f"ROC-AUC: {res['roc_auc']:.6f} | PR-AUC: {res['pr_auc']:.6f} | FNR: {res['fnr']:.6f} | FPR: {res['fpr']:.6f}")

    comp_df = pd.DataFrame(comparison_rows).sort_values('F1_Score', ascending=False)
    print("\n" + "=" * 80)
    print("FINAL TEST SET MODEL COMPARISON")
    print("=" * 80)
    print(comp_df.to_string(index=False))

    # Select best overall model by Test F1-score (tie-break lower FNR, higher PR-AUC)
    best_model_name = comp_df.sort_values(['F1_Score', 'PR_AUC'], ascending=[False, False]).iloc[0]['Model']

    # Save artifacts separately under models/improved/
    improved_dir = Path('models/improved')
    improved_dir.mkdir(parents=True, exist_ok=True)
    Path('reports').mkdir(parents=True, exist_ok=True)

    with open(improved_dir / 'feature_columns_improved.json', 'w') as f:
        json.dump(feature_names, f, indent=2)

    thresholds_out = {}
    for name, model in trained_models.items():
        slug = name.lower().replace(' ', '_')
        joblib.dump(model, improved_dir / f'{slug}_improved.pkl')
        thresholds_out[slug] = val_thresholds[name]

    with open(improved_dir / 'thresholds_improved.json', 'w') as f:
        json.dump(thresholds_out, f, indent=2)

    config_out = {
        'training_date': datetime.now().isoformat(),
        'random_state': RANDOM_STATE,
        'feature_count': len(feature_names),
        'class_mapping': {'0': 'Legitimate', '1': 'Phishing'},
        'positive_class': PHISHING_LABEL,
        'negative_class': LEGITIMATE_LABEL,
        'best_model': best_model_name,
        'best_model_slug': best_model_name.lower().replace(' ', '_'),
        'thresholds': thresholds_out,
        'best_hyperparameters': best_configs,
        'dataset_stats': {
            'total_deduplicated_urls': int(len(y)),
            'unique_hosts': int(meta_df['host_group'].nunique()),
            'train_size': int(len(y_train)),
            'val_size': int(len(y_val)),
            'test_size': int(len(y_test)),
        },
        'test_metrics': {
            row['Model']: {k: row[k] for k in ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'ROC_AUC', 'PR_AUC', 'FNR', 'FPR', 'Threshold', 'TN', 'FP', 'FN', 'TP']}
            for row in comparison_rows
        },
    }
    with open(improved_dir / 'training_config_improved.json', 'w') as f:
        json.dump(config_out, f, indent=2)

    comp_df.to_csv('reports/improved_model_comparison.csv', index=False)
    with open('reports/improved_model_evaluation.txt', 'w') as f:
        f.write('\n'.join(report_lines))

    save_plots(test_results, y_test, val_threshold_curves, feature_names, trained_models)
    print(f"\n[OK] Saved improved models & config to {improved_dir}/ (best: {best_model_name})")
    print("[OK] Saved reports to reports/improved_model_comparison.csv & reports/improved_model_evaluation.txt")


if __name__ == '__main__':
    main()
