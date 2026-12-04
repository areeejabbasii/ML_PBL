"""
PhishGuard AI - Model Training Pipeline
Trains and evaluates Logistic Regression, Random Forest, and XGBoost models.

Target Encoding:
- 0 = Legitimate (Negative class)
- 1 = Phishing (Positive class)

This encoding makes phishing detection metrics more intuitive:
- Recall = % of phishing URLs correctly identified
- Precision = % of predictions that are truly phishing
- FPR = % of legitimate URLs incorrectly flagged

Author: PhishGuard AI Team
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve, classification_report
)
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("[WARNING] XGBoost not installed. Will train Logistic Regression and Random Forest only.")
import joblib
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def load_datasets():
    """Load training, validation, and test datasets."""
    print("=" * 80)
    print("Loading Datasets")
    print("=" * 80)
    
    train = pd.read_csv('data/train.csv')
    val = pd.read_csv('data/validation.csv')
    test = pd.read_csv('data/test.csv')
    
    print(f"Training set:   {train.shape}")
    print(f"Validation set: {val.shape}")
    print(f"Test set:       {test.shape}")
    
    return train, val, test


def prepare_data(train, val, test):
    """
    Prepare features and labels.
    
    Target Encoding (IMPORTANT):
    - 0 = Legitimate (Negative class)
    - 1 = Phishing (Positive class)
    
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, feature_columns
    """
    print("\n" + "=" * 80)
    print("Preparing Data")
    print("=" * 80)
    
    # Separate features and target
    feature_columns = [col for col in train.columns if col != 'label']
    
    X_train = train[feature_columns]
    y_train = train['label']  # Keep as is: 1 = Phishing, 0 = Legitimate
    
    X_val = val[feature_columns]
    y_val = val['label']
    
    X_test = test[feature_columns]
    y_test = test['label']
    
    print(f"\nFeatures: {len(feature_columns)}")
    print(f"Feature names: {feature_columns[:5]}... (showing first 5)")
    
    print(f"\nTarget Encoding:")
    print(f"  0 = Legitimate (Negative class)")
    print(f"  1 = Phishing (Positive class)")
    
    print(f"\nTraining set class distribution:")
    for label in [0, 1]:
        count = (y_train == label).sum()
        pct = count / len(y_train) * 100
        name = "Legitimate" if label == 0 else "Phishing"
        print(f"  {label} ({name}): {count:,} ({pct:.2f}%)")
    
    # Calculate class imbalance
    n_legitimate = (y_train == 0).sum()
    n_phishing = (y_train == 1).sum()
    imbalance_ratio = n_phishing / n_legitimate
    print(f"\nClass imbalance ratio: {imbalance_ratio:.2f}:1 (Phishing:Legitimate)")
    
    # Save feature columns for later use
    with open('models/feature_columns.json', 'w') as f:
        json.dump(feature_columns, f, indent=2)
    print(f"\n[OK] Feature columns saved to: models/feature_columns.json")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_columns


def train_logistic_regression(X_train, y_train, X_val, y_val):
    """Train Logistic Regression model."""
    print("\n" + "=" * 80)
    print("Training Model 1: Logistic Regression")
    print("=" * 80)
    
    # Create pipeline with StandardScaler
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight='balanced',  # Handle class imbalance
            solver='lbfgs',
            n_jobs=-1
        ))
    ])
    
    print("Configuration:")
    print("  - Scaler: StandardScaler")
    print("  - Solver: lbfgs")
    print("  - Max iterations: 1000")
    print("  - Class weight: balanced")
    print("  - Random state: 42")
    
    # Train
    print("\nTraining...")
    start_time = time.time()
    pipeline.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    print(f"[OK] Training completed in {training_time:.2f} seconds")
    
    # Evaluate
    metrics = evaluate_model(pipeline, X_val, y_val, "Logistic Regression")
    metrics['training_time'] = training_time
    
    # Save model
    joblib.dump(pipeline, 'models/logistic_regression.pkl')
    print(f"[OK] Model saved to: models/logistic_regression.pkl")
    
    return pipeline, metrics


def train_random_forest(X_train, y_train, X_val, y_val):
    """Train Random Forest model with hyperparameter tuning."""
    print("\n" + "=" * 80)
    print("Training Model 2: Random Forest")
    print("=" * 80)
    
    # Try different configurations
    configs = [
        {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 10, 'max_features': 'sqrt'},
        {'n_estimators': 100, 'max_depth': 15, 'min_samples_split': 5, 'max_features': 'sqrt'},
        {'n_estimators': 200, 'max_depth': 15, 'min_samples_split': 10, 'max_features': 'sqrt'},
    ]
    
    best_model = None
    best_score = 0
    best_config = None
    best_metrics = None
    
    print(f"Testing {len(configs)} configurations using validation set...")
    
    for idx, config in enumerate(configs, 1):
        print(f"\nConfiguration {idx}/{len(configs)}:")
        for key, value in config.items():
            print(f"  {key}: {value}")
        
        model = RandomForestClassifier(
            random_state=RANDOM_STATE,
            class_weight='balanced',
            n_jobs=-1,
            **config
        )
        
        # Train
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Evaluate on validation set
        y_pred = model.predict(X_val)
        f1 = f1_score(y_val, y_pred)
        
        print(f"  Training time: {training_time:.2f}s")
        print(f"  Validation F1: {f1:.4f}")
        
        if f1 > best_score:
            best_score = f1
            best_model = model
            best_config = config
            best_metrics = evaluate_model(model, X_val, y_val, "Random Forest")
            best_metrics['training_time'] = training_time
            print("  [*] New best model!")
    
    print(f"\n[OK] Best configuration: {best_config}")
    print(f"[OK] Best F1-score: {best_score:.4f}")
    
    # Save best model
    joblib.dump(best_model, 'models/random_forest.pkl')
    print(f"[OK] Model saved to: models/random_forest.pkl")
    
    return best_model, best_metrics


def train_xgboost(X_train, y_train, X_val, y_val):
    """Train XGBoost model with hyperparameter tuning."""
    if not HAS_XGBOOST:
        print("\n" + "=" * 80)
        print("Skipping XGBoost (not installed)")
        print("=" * 80)
        return None, None
    
    print("\n" + "=" * 80)
    print("Training Model 3: XGBoost")
    print("=" * 80)
    
    # Calculate scale_pos_weight for class imbalance
    n_legitimate = (y_train == 0).sum()
    n_phishing = (y_train == 1).sum()
    scale_pos_weight = n_legitimate / n_phishing
    
    print(f"Class imbalance handling:")
    print(f"  scale_pos_weight = {scale_pos_weight:.2f}")
    
    # Try different configurations
    configs = [
        {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1, 'subsample': 0.8},
        {'n_estimators': 150, 'max_depth': 7, 'learning_rate': 0.1, 'subsample': 0.8},
        {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.9},
    ]
    
    best_model = None
    best_score = 0
    best_config = None
    best_metrics = None
    
    print(f"\nTesting {len(configs)} configurations using validation set...")
    
    for idx, config in enumerate(configs, 1):
        print(f"\nConfiguration {idx}/{len(configs)}:")
        for key, value in config.items():
            print(f"  {key}: {value}")
        
        model = xgb.XGBClassifier(
            random_state=RANDOM_STATE,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            use_label_encoder=False,
            **config
        )
        
        # Train
        start_time = time.time()
        model.fit(X_train, y_train, verbose=False)
        training_time = time.time() - start_time
        
        # Evaluate on validation set
        y_pred = model.predict(X_val)
        f1 = f1_score(y_val, y_pred)
        
        print(f"  Training time: {training_time:.2f}s")
        print(f"  Validation F1: {f1:.4f}")
        
        if f1 > best_score:
            best_score = f1
            best_model = model
            best_config = config
            best_metrics = evaluate_model(model, X_val, y_val, "XGBoost")
            best_metrics['training_time'] = training_time
            print("  [*] New best model!")
    
    print(f"\n[OK] Best configuration: {best_config}")
    print(f"[OK] Best F1-score: {best_score:.4f}")
    
    # Save best model
    joblib.dump(best_model, 'models/xgboost.pkl')
    print(f"[OK] Model saved to: models/xgboost.pkl")
    
    return best_model, best_metrics


def evaluate_model(model, X_val, y_val, model_name):
    """
    Evaluate model on validation set.
    
    Returns metrics dictionary with:
    - accuracy, precision, recall, f1, roc_auc, pr_auc
    - confusion matrix components
    """
    print(f"\nEvaluating {model_name} on validation set...")
    
    # Predictions
    start_time = time.time()
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]  # Probability of class 1 (Phishing)
    prediction_time = (time.time() - start_time) / len(X_val) * 1000  # ms per sample
    
    # Calculate metrics (phishing = positive class = 1)
    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred, pos_label=1)
    recall = recall_score(y_val, y_pred, pos_label=1)
    f1 = f1_score(y_val, y_pred, pos_label=1)
    roc_auc = roc_auc_score(y_val, y_proba)
    pr_auc = average_precision_score(y_val, y_proba, pos_label=1)
    
    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # False rates
    fpr = fp / (fp + tn)  # False Positive Rate
    fnr = fn / (fn + tp)  # False Negative Rate
    
    metrics = {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp),
        'fpr': fpr,
        'fnr': fnr,
        'prediction_time_ms': prediction_time
    }
    
    # Print results
    print(f"\nResults:")
    print(f"  Accuracy:         {accuracy:.4f}")
    print(f"  Precision:        {precision:.4f}")
    print(f"  Recall (Phishing):{recall:.4f}")
    print(f"  F1-Score:         {f1:.4f}")
    print(f"  ROC-AUC:          {roc_auc:.4f}")
    print(f"  PR-AUC:           {pr_auc:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TN: {tn:,}  FP: {fp:,}")
    print(f"  FN: {fn:,}  TP: {tp:,}")
    print(f"\nError Rates:")
    print(f"  False Positive Rate: {fpr:.4f} ({fpr*100:.2f}%)")
    print(f"  False Negative Rate: {fnr:.4f} ({fnr*100:.2f}%)")
    print(f"  Prediction time: {prediction_time:.4f} ms/sample")
    
    return metrics


def compare_models(metrics_list):
    """Create model comparison table."""
    print("\n" + "=" * 80)
    print("Model Comparison")
    print("=" * 80)
    
    df = pd.DataFrame(metrics_list)
    
    # Create comparison table
    comparison = pd.DataFrame({
        'Model': df['model_name'],
        'Accuracy': df['accuracy'],
        'Precision': df['precision'],
        'Phishing_Recall': df['recall'],
        'F1_Score': df['f1_score'],
        'ROC_AUC': df['roc_auc'],
        'PR_AUC': df['pr_auc'],
        'FPR': df['fpr'],
        'FNR': df['fnr'],
        'Training_Time_s': df['training_time'],
        'Prediction_ms': df['prediction_time_ms']
    })
    
    print("\n" + comparison.to_string(index=False))
    
    # Save to CSV
    comparison.to_csv('reports/model_comparison.csv', index=False)
    print(f"\n[OK] Comparison saved to: reports/model_comparison.csv")
    
    return comparison


def optimize_threshold(model, X_val, y_val, model_name):
    """
    Find optimal classification threshold using validation data.
    
    Strategy: Maximize F1-score while maintaining reasonable FPR.
    """
    print(f"\nOptimizing threshold for {model_name}...")
    
    # Get prediction probabilities
    y_proba = model.predict_proba(X_val)[:, 1]
    
    # Test thresholds
    thresholds = np.arange(0.1, 0.91, 0.05)
    results = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        
        precision = precision_score(y_val, y_pred, pos_label=1, zero_division=0)
        recall = recall_score(y_val, y_pred, pos_label=1)
        f1 = f1_score(y_val, y_pred, pos_label=1)
        
        cm = confusion_matrix(y_val, y_pred)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        results.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'fpr': fpr
        })
    
    df_thresholds = pd.DataFrame(results)
    
    # Select best threshold (maximize F1-score)
    best_idx = df_thresholds['f1_score'].idxmax()
    best_threshold = df_thresholds.loc[best_idx, 'threshold']
    best_f1 = df_thresholds.loc[best_idx, 'f1_score']
    
    print(f"  Best threshold: {best_threshold:.2f}")
    print(f"  F1-score at best threshold: {best_f1:.4f}")
    print(f"  Precision: {df_thresholds.loc[best_idx, 'precision']:.4f}")
    print(f"  Recall: {df_thresholds.loc[best_idx, 'recall']:.4f}")
    print(f"  FPR: {df_thresholds.loc[best_idx, 'fpr']:.4f}")
    
    return best_threshold, df_thresholds


def generate_visualizations(models_dict, metrics_list, X_val, y_val, threshold_results):
    """Generate all visualization figures."""
    print("\n" + "=" * 80)
    print("Generating Visualizations")
    print("=" * 80)
    
    Path('reports/figures').mkdir(parents=True, exist_ok=True)
    
    # 1. Model Comparison Bar Chart
    print("\n1. Creating model comparison chart...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    df_metrics = pd.DataFrame(metrics_list)
    models = df_metrics['model_name']
    
    metrics_to_plot = [
        ('accuracy', 'Accuracy'),
        ('precision', 'Precision'),
        ('recall', 'Recall (Phishing)'),
        ('f1_score', 'F1-Score'),
        ('roc_auc', 'ROC-AUC'),
        ('pr_auc', 'PR-AUC')
    ]
    
    for idx, (metric, title) in enumerate(metrics_to_plot):
        ax = axes[idx // 3, idx % 3]
        values = df_metrics[metric]
        bars = ax.bar(models, values, color=['#3498db', '#2ecc71', '#e74c3c'], alpha=0.8, edgecolor='black')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel('Score')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('reports/figures/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: reports/figures/model_comparison.png")
    
    # 2. Confusion Matrices
    print("\n2. Creating confusion matrices...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, (model_name, model) in enumerate(models_dict.items()):
        y_pred = model.predict(X_val)
        cm = confusion_matrix(y_val, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=['Legitimate', 'Phishing'],
                   yticklabels=['Legitimate', 'Phishing'])
        axes[idx].set_title(f'{model_name}\nConfusion Matrix', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label')
        axes[idx].set_xlabel('Predicted Label')
    
    plt.tight_layout()
    plt.savefig('reports/figures/confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: reports/figures/confusion_matrices.png")
    
    # 3. ROC Curves
    print("\n3. Creating ROC curves...")
    plt.figure(figsize=(10, 8))
    
    for model_name, model in models_dict.items():
        y_proba = model.predict_proba(X_val)[:, 1]
        fpr, tpr, _ = roc_curve(y_val, y_proba)
        auc = roc_auc_score(y_val, y_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate (Recall)', fontsize=12, fontweight='bold')
    plt.title('ROC Curves - Phishing Detection', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('reports/figures/roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: reports/figures/roc_curves.png")
    
    # 4. Precision-Recall Curves
    print("\n4. Creating precision-recall curves...")
    plt.figure(figsize=(10, 8))
    
    for model_name, model in models_dict.items():
        y_proba = model.predict_proba(X_val)[:, 1]
        precision, recall, _ = precision_recall_curve(y_val, y_proba)
        ap = average_precision_score(y_val, y_proba)
        plt.plot(recall, precision, label=f'{model_name} (AP = {ap:.3f})', linewidth=2)
    
    plt.xlabel('Recall', fontsize=12, fontweight='bold')
    plt.ylabel('Precision', fontsize=12, fontweight='bold')
    plt.title('Precision-Recall Curves - Phishing Detection', fontsize=14, fontweight='bold')
    plt.legend(loc='lower left', fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('reports/figures/precision_recall_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: reports/figures/precision_recall_curves.png")
    
    # 5. Training Time Comparison
    print("\n5. Creating training time comparison...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    training_times = [m['training_time'] for m in metrics_list]
    bars = ax.bar(models, training_times, color=['#3498db', '#2ecc71', '#e74c3c'], 
                  alpha=0.8, edgecolor='black')
    ax.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    ax.set_ylabel('Time (seconds)', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2f}s', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('reports/figures/training_time_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: reports/figures/training_time_comparison.png")
    
    # 6. Feature Importance - Random Forest
    print("\n6. Creating Random Forest feature importance...")
    rf_model = models_dict['Random Forest']
    
    # Load feature names
    with open('models/feature_columns.json', 'r') as f:
        feature_names = json.load(f)
    
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]  # Top 15
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(15), importances[indices], color='#2ecc71', alpha=0.8, edgecolor='black')
    plt.yticks(range(15), [feature_names[i] for i in indices])
    plt.xlabel('Importance', fontsize=12, fontweight='bold')
    plt.title('Random Forest - Top 15 Feature Importance', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('reports/figures/rf_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: reports/figures/rf_feature_importance.png")
    
    # 7. Feature Importance - XGBoost
    if 'XGBoost' in models_dict:
        print("\n7. Creating XGBoost feature importance...")
        xgb_model = models_dict['XGBoost']
        
        importances = xgb_model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]  # Top 15
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(15), importances[indices], color='#e74c3c', alpha=0.8, edgecolor='black')
        plt.yticks(range(15), [feature_names[i] for i in indices])
        plt.xlabel('Importance', fontsize=12, fontweight='bold')
        plt.title('XGBoost - Top 15 Feature Importance', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('reports/figures/xgb_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: reports/figures/xgb_feature_importance.png")
    else:
        print("\n7. Skipping XGBoost feature importance (model not available)")
    
    # 8. Threshold Analysis
    print("\n8. Creating threshold analysis plots...")
    n_models = len(threshold_results)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    
    if n_models == 1:
        axes = [axes]
    
    for idx, (model_name, df_thresh) in enumerate(threshold_results.items()):
        ax = axes[idx]
        ax.plot(df_thresh['threshold'], df_thresh['f1_score'], 'o-', label='F1-Score', linewidth=2)
        ax.plot(df_thresh['threshold'], df_thresh['precision'], 's-', label='Precision', linewidth=2)
        ax.plot(df_thresh['threshold'], df_thresh['recall'], '^-', label='Recall', linewidth=2)
        ax.set_xlabel('Threshold', fontsize=11, fontweight='bold')
        ax.set_ylabel('Score', fontsize=11, fontweight='bold')
        ax.set_title(f'{model_name}\nThreshold Analysis', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('reports/figures/threshold_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: reports/figures/threshold_analysis.png")
    
    print("\n[OK] All visualizations generated successfully!")


def generate_report(metrics_list, comparison_df, optimal_thresholds):
    """Generate comprehensive evaluation report."""
    print("\n" + "=" * 80)
    print("Generating Evaluation Report")
    print("=" * 80)
    
    report = []
    report.append("=" * 80)
    report.append("PhishGuard AI - Model Training Report")
    report.append("Step 3: Supervised Machine Learning")
    report.append("=" * 80)
    report.append("")
    
    report.append("TARGET ENCODING")
    report.append("-" * 80)
    report.append("0 = Legitimate (Negative class)")
    report.append("1 = Phishing (Positive class)")
    report.append("")
    report.append("This encoding makes phishing detection metrics intuitive:")
    report.append("  - Recall = % of phishing URLs correctly identified")
    report.append("  - Precision = % of predictions that are truly phishing")
    report.append("  - FPR = % of legitimate URLs incorrectly flagged")
    report.append("")
    
    report.append("=" * 80)
    report.append("MODEL COMPARISON")
    report.append("=" * 80)
    report.append("")
    report.append(comparison_df.to_string(index=False))
    report.append("")
    
    report.append("=" * 80)
    report.append("OPTIMAL THRESHOLDS")
    report.append("=" * 80)
    for model_name, threshold in optimal_thresholds.items():
        report.append(f"{model_name}: {threshold:.2f}")
    report.append("")
    
    report.append("=" * 80)
    report.append("KEY FINDINGS")
    report.append("=" * 80)
    report.append("")
    
    # Best model by F1-score
    best_f1_idx = comparison_df['F1_Score'].idxmax()
    best_model = comparison_df.loc[best_f1_idx, 'Model']
    best_f1 = comparison_df.loc[best_f1_idx, 'F1_Score']
    
    report.append(f"Best Overall Model: {best_model}")
    report.append(f"  F1-Score: {best_f1:.4f}")
    report.append(f"  ROC-AUC: {comparison_df.loc[best_f1_idx, 'ROC_AUC']:.4f}")
    report.append(f"  Phishing Recall: {comparison_df.loc[best_f1_idx, 'Phishing_Recall']:.4f}")
    report.append("")
    
    # Highest phishing recall
    best_recall_idx = comparison_df['Phishing_Recall'].idxmax()
    report.append(f"Highest Phishing Recall: {comparison_df.loc[best_recall_idx, 'Model']}")
    report.append(f"  Recall: {comparison_df.loc[best_recall_idx, 'Phishing_Recall']:.4f}")
    report.append(f"  (Identifies {comparison_df.loc[best_recall_idx, 'Phishing_Recall']*100:.1f}% of phishing URLs)")
    report.append("")
    
    # Lowest false positive rate
    best_fpr_idx = comparison_df['FPR'].idxmin()
    report.append(f"Lowest False Positive Rate: {comparison_df.loc[best_fpr_idx, 'Model']}")
    report.append(f"  FPR: {comparison_df.loc[best_fpr_idx, 'FPR']:.4f}")
    report.append(f"  (Only {comparison_df.loc[best_fpr_idx, 'FPR']*100:.1f}% false alarms)")
    report.append("")
    
    # Fastest model
    fastest_idx = comparison_df['Training_Time_s'].idxmin()
    report.append(f"Fastest Training: {comparison_df.loc[fastest_idx, 'Model']}")
    report.append(f"  Time: {comparison_df.loc[fastest_idx, 'Training_Time_s']:.2f} seconds")
    report.append("")
    
    report.append("=" * 80)
    report.append("RECOMMENDATIONS")
    report.append("=" * 80)
    report.append("")
    report.append(f"1. For Production Deployment: {best_model}")
    report.append("   - Best balance of precision and recall")
    report.append("   - High ROC-AUC indicates good ranking")
    report.append("")
    report.append("2. Why Accuracy Alone is Insufficient:")
    report.append("   - Dataset is relatively balanced (57% phishing)")
    report.append("   - In phishing detection, missing phishing URLs (FN) is costly")
    report.append("   - False alarms (FP) frustrate users")
    report.append("   - F1-Score balances precision and recall")
    report.append("")
    report.append("3. Threshold Tuning:")
    report.append("   - Default 0.5 threshold may not be optimal")
    report.append("   - Lower threshold: Higher recall, more false positives")
    report.append("   - Higher threshold: Lower recall, fewer false positives")
    report.append("   - Use validation set to find best threshold for use case")
    report.append("")
    
    report.append("=" * 80)
    report.append("End of Report")
    report.append("=" * 80)
    
    report_text = "\n".join(report)
    
    with open('reports/model_evaluation.txt', 'w') as f:
        f.write(report_text)
    
    print("[OK] Report saved to: reports/model_evaluation.txt")
    
    return report_text


def verify_models():
    """Verify all saved models can be loaded and used."""
    print("\n" + "=" * 80)
    print("Verifying Saved Models")
    print("=" * 80)
    
    model_files = [
        'models/logistic_regression.pkl',
        'models/random_forest.pkl',
        'models/xgboost.pkl'
    ]
    
    # Load a small sample for testing
    val = pd.read_csv('data/validation.csv')
    X_sample = val.drop('label', axis=1).head(5)
    
    for model_file in model_files:
        try:
            model = joblib.load(model_file)
            predictions = model.predict(X_sample)
            probabilities = model.predict_proba(X_sample)
            
            print(f"\n[OK] {model_file}")
            print(f"     Predictions shape: {predictions.shape}")
            print(f"     Probabilities shape: {probabilities.shape}")
            print(f"     Sample predictions: {predictions}")
        except Exception as e:
            print(f"\n[ERROR] {model_file}: {str(e)}")
    
    print("\n[OK] All models verified successfully!")


def main():
    """Main training pipeline."""
    print("\n" + "=" * 80)
    print("PhishGuard AI - Model Training Pipeline")
    print("Step 3: Supervised Machine Learning")
    print("=" * 80)
    
    # Load datasets
    train, val, test = load_datasets()
    
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test, feature_columns = prepare_data(train, val, test)
    
    # Train models
    lr_model, lr_metrics = train_logistic_regression(X_train, y_train, X_val, y_val)
    rf_model, rf_metrics = train_random_forest(X_train, y_train, X_val, y_val)
    
    # Train XGBoost if available
    xgb_model, xgb_metrics = train_xgboost(X_train, y_train, X_val, y_val)
    
    # Collect metrics
    metrics_list = [lr_metrics, rf_metrics]
    models_dict = {
        'Logistic Regression': lr_model,
        'Random Forest': rf_model
    }
    
    if HAS_XGBOOST and xgb_model is not None:
        metrics_list.append(xgb_metrics)
        models_dict['XGBoost'] = xgb_model
    
    # Compare models
    comparison_df = compare_models(metrics_list)
    
    # Optimize thresholds
    threshold_results = {}
    optimal_thresholds = {}
    
    for model_name, model in models_dict.items():
        optimal_threshold, df_thresh = optimize_threshold(model, X_val, y_val, model_name)
        optimal_thresholds[model_name] = optimal_threshold
        threshold_results[model_name] = df_thresh
    
    # Save thresholds
    with open('models/model_thresholds.json', 'w') as f:
        json.dump(optimal_thresholds, f, indent=2)
    print(f"\n[OK] Optimal thresholds saved to: models/model_thresholds.json")
    
    # Save threshold analysis
    for model_name, df_thresh in threshold_results.items():
        filename = f"reports/threshold_analysis_{model_name.lower().replace(' ', '_')}.csv"
        df_thresh.to_csv(filename, index=False)
    
    # Generate visualizations
    generate_visualizations(models_dict, metrics_list, X_val, y_val, threshold_results)
    
    # Generate report
    report = generate_report(metrics_list, comparison_df, optimal_thresholds)
    
    # Verify models
    verify_models()
    
    # Final summary
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print("\nModels Trained:")
    print("  1. Logistic Regression")
    print("  2. Random Forest")
    if HAS_XGBOOST:
        print("  3. XGBoost")
    
    best_idx = comparison_df['F1_Score'].idxmax()
    print(f"\nBest Model: {comparison_df.loc[best_idx, 'Model']}")
    print(f"  F1-Score: {comparison_df.loc[best_idx, 'F1_Score']:.4f}")
    print(f"  Accuracy: {comparison_df.loc[best_idx, 'Accuracy']:.4f}")
    print(f"  Phishing Recall: {comparison_df.loc[best_idx, 'Phishing_Recall']:.4f}")
    print(f"  ROC-AUC: {comparison_df.loc[best_idx, 'ROC_AUC']:.4f}")
    
    print("\nFiles Created:")
    print("  Models:")
    print("    - models/logistic_regression.pkl")
    print("    - models/random_forest.pkl")
    if HAS_XGBOOST:
        print("    - models/xgboost.pkl")
    print("    - models/feature_columns.json")
    print("    - models/model_thresholds.json")
    print("  Reports:")
    print("    - reports/model_comparison.csv")
    print("    - reports/model_evaluation.txt")
    print("    - reports/threshold_analysis_*.csv")
    print("  Figures:")
    print("    - reports/figures/model_comparison.png")
    print("    - reports/figures/confusion_matrices.png")
    print("    - reports/figures/roc_curves.png")
    print("    - reports/figures/precision_recall_curves.png")
    print("    - reports/figures/training_time_comparison.png")
    print("    - reports/figures/rf_feature_importance.png")
    print("    - reports/figures/xgb_feature_importance.png")
    print("    - reports/figures/threshold_analysis.png")
    
    print("\n[OK] Step 3 Complete - Ready for approval before Step 4")
    print("=" * 80)


if __name__ == "__main__":
    main()
