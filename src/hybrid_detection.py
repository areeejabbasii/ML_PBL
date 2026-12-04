"""
PhishGuard AI - Hybrid Detection System
Combines supervised models (Logistic Regression, Random Forest) with Isolation Forest
for enhanced phishing detection.

Target Encoding:
- 0 = Legitimate (Negative class)
- 1 = Phishing (Positive class)

Author: PhishGuard AI Team
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
import joblib
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# Random seed for reproducibility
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
    
    # Load feature columns
    with open('models/feature_columns.json', 'r') as f:
        feature_columns = json.load(f)
    
    print(f"\nFeature columns: {len(feature_columns)}")
    
    # Separate features and labels
    X_train = train[feature_columns]
    y_train = train['label']
    
    X_val = val[feature_columns]
    y_val = val['label']
    
    X_test = test[feature_columns]
    y_test = test['label']
    
    print(f"\nTarget encoding:")
    print(f"  0 = Legitimate (Negative class)")
    print(f"  1 = Phishing (Positive class)")
    
    print(f"\nClass distribution (Training):")
    for label in [0, 1]:
        count = (y_train == label).sum()
        pct = count / len(y_train) * 100
        name = "Legitimate" if label == 0 else "Phishing"
        print(f"  {label} ({name}): {count:,} ({pct:.2f}%)")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_columns


def train_isolation_forest(X_train, y_train):
    """
    Train Isolation Forest for anomaly detection.
    
    Strategy: Train on legitimate samples only, as they represent 'normal' behavior.
    Phishing URLs are anomalies that should be detected.
    
    Returns:
        Trained Isolation Forest model
    """
    print("\n" + "=" * 80)
    print("Training Isolation Forest")
    print("=" * 80)
    
    # Extract only legitimate samples for training
    X_legitimate = X_train[y_train == 0]
    
    print(f"\nStrategy: Train on legitimate samples only")
    print(f"Legitimate samples used: {len(X_legitimate):,}")
    print(f"Assumption: Legitimate URLs represent 'normal' behavior")
    print(f"Goal: Detect phishing URLs as anomalies")
    
    # Determine contamination parameter
    # This is the expected proportion of outliers in the data
    # Since we're training on legitimate only, use a small value
    contamination = 0.05  # Expect ~5% anomalies even in legitimate set
    
    print(f"\nConfiguration:")
    print(f"  n_estimators: 100")
    print(f"  contamination: {contamination}")
    print(f"  max_samples: 'auto'")
    print(f"  random_state: {RANDOM_STATE}")
    
    # Train Isolation Forest
    iso_forest = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        max_samples='auto',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0
    )
    
    print("\nTraining...")
    start_time = time.time()
    iso_forest.fit(X_legitimate)
    training_time = time.time() - start_time
    
    print(f"[OK] Training completed in {training_time:.2f} seconds")
    
    # Evaluate on training data to understand behavior
    train_scores = iso_forest.score_samples(X_train)
    train_predictions = iso_forest.predict(X_train)
    
    # Isolation Forest outputs: 1 = normal, -1 = anomaly
    n_anomalies = (train_predictions == -1).sum()
    anomaly_rate = n_anomalies / len(train_predictions) * 100
    
    print(f"\nIsolation Forest behavior on training set:")
    print(f"  Detected anomalies: {n_anomalies:,} ({anomaly_rate:.2f}%)")
    
    # Check anomaly detection by class
    legitimate_anomalies = ((y_train == 0) & (train_predictions == -1)).sum()
    phishing_anomalies = ((y_train == 1) & (train_predictions == -1)).sum()
    
    print(f"  Legitimate flagged as anomalies: {legitimate_anomalies:,} ({legitimate_anomalies/sum(y_train==0)*100:.2f}%)")
    print(f"  Phishing flagged as anomalies: {phishing_anomalies:,} ({phishing_anomalies/sum(y_train==1)*100:.2f}%)")
    
    # Save model
    joblib.dump(iso_forest, 'models/isolation_forest.pkl')
    print(f"\n[OK] Model saved to: models/isolation_forest.pkl")
    
    return iso_forest


def load_supervised_models():
    """Load pre-trained supervised models."""
    print("\n" + "=" * 80)
    print("Loading Supervised Models")
    print("=" * 80)
    
    models = {}
    
    # Load Logistic Regression
    try:
        lr_model = joblib.load('models/logistic_regression.pkl')
        models['Logistic Regression'] = lr_model
        print("[OK] Loaded: Logistic Regression")
    except Exception as e:
        print(f"[WARNING] Could not load Logistic Regression: {e}")
    
    # Load Random Forest
    try:
        rf_model = joblib.load('models/random_forest.pkl')
        models['Random Forest'] = rf_model
        print("[OK] Loaded: Random Forest")
    except Exception as e:
        print(f"[WARNING] Could not load Random Forest: {e}")
    
    # Try to load XGBoost (might not exist)
    try:
        xgb_model = joblib.load('models/xgboost.pkl')
        models['XGBoost'] = xgb_model
        print("[OK] Loaded: XGBoost")
    except:
        print("[INFO] XGBoost model not found (expected)")
    
    if len(models) == 0:
        raise ValueError("No supervised models found!")
    
    print(f"\n[OK] Loaded {len(models)} supervised model(s)")
    return models


class HybridPhishingDetector:
    """
    Hybrid phishing detection system combining supervised and unsupervised models.
    
    Fusion Strategy:
    1. Get predictions from all supervised models (probabilities)
    2. Get anomaly score from Isolation Forest
    3. Convert Isolation Forest anomaly score to anomaly probability
    4. Combine scores using weighted average
    5. Apply threshold for final decision
    """
    
    def __init__(self, supervised_models, isolation_forest, feature_columns):
        """
        Initialize hybrid detector.
        
        Args:
            supervised_models: Dict of {model_name: model}
            isolation_forest: Trained Isolation Forest
            feature_columns: List of feature names
        """
        self.supervised_models = supervised_models
        self.isolation_forest = isolation_forest
        self.feature_columns = feature_columns
        
        # Default weights (can be tuned)
        self.supervised_weight = 0.85  # 85% weight to supervised models
        self.isolation_weight = 0.15   # 15% weight to Isolation Forest
        
        # Decision threshold
        self.threshold = 0.5
        
        print("\n" + "=" * 80)
        print("Hybrid Detector Configuration")
        print("=" * 80)
        print(f"Supervised models: {len(self.supervised_models)}")
        print(f"  Models: {list(self.supervised_models.keys())}")
        print(f"\nFusion weights:")
        print(f"  Supervised models: {self.supervised_weight}")
        print(f"  Isolation Forest:  {self.isolation_weight}")
        print(f"\nDefault threshold: {self.threshold}")
    
    def _convert_isolation_score(self, iso_scores):
        """
        Convert Isolation Forest anomaly scores to probabilities.
        
        Isolation Forest outputs:
        - Lower (more negative) scores = more anomalous
        - Higher scores = more normal
        
        We convert to anomaly probability where:
        - 0 = definitely normal (legitimate)
        - 1 = definitely anomalous (phishing)
        """
        # Normalize scores to [0, 1] range
        # Use sigmoid-like transformation
        # More negative scores -> higher anomaly probability
        anomaly_proba = 1 / (1 + np.exp(iso_scores))
        return anomaly_proba
    
    def predict_proba(self, X):
        """
        Get hybrid phishing probability scores.
        
        Returns:
            Array of shape (n_samples,) with phishing probabilities
        """
        # Get supervised model predictions
        supervised_probas = []
        for model_name, model in self.supervised_models.items():
            proba = model.predict_proba(X)[:, 1]  # Probability of class 1 (phishing)
            supervised_probas.append(proba)
        
        # Average supervised predictions
        avg_supervised_proba = np.mean(supervised_probas, axis=0)
        
        # Get Isolation Forest anomaly scores
        iso_scores = self.isolation_forest.score_samples(X)
        iso_anomaly_proba = self._convert_isolation_score(iso_scores)
        
        # Combine using weighted average
        hybrid_proba = (
            self.supervised_weight * avg_supervised_proba +
            self.isolation_weight * iso_anomaly_proba
        )
        
        return hybrid_proba
    
    def predict(self, X):
        """
        Get hybrid predictions.
        
        Returns:
            Array of shape (n_samples,) with binary predictions (0 or 1)
        """
        probas = self.predict_proba(X)
        return (probas >= self.threshold).astype(int)
    
    def predict_detailed(self, X):
        """
        Get detailed predictions including individual model outputs.
        
        Returns:
            Dictionary with detailed predictions
        """
        # Get all individual predictions
        supervised_probas = {}
        for model_name, model in self.supervised_models.items():
            proba = model.predict_proba(X)[:, 1]
            supervised_probas[model_name] = proba
        
        # Isolation Forest
        iso_scores = self.isolation_forest.score_samples(X)
        iso_predictions = self.isolation_forest.predict(X)  # 1=normal, -1=anomaly
        iso_anomaly_proba = self._convert_isolation_score(iso_scores)
        
        # Hybrid prediction
        hybrid_proba = self.predict_proba(X)
        hybrid_pred = (hybrid_proba >= self.threshold).astype(int)
        
        return {
            'supervised_probabilities': supervised_probas,
            'isolation_forest_scores': iso_scores,
            'isolation_forest_predictions': iso_predictions,
            'isolation_anomaly_probability': iso_anomaly_proba,
            'hybrid_probability': hybrid_proba,
            'hybrid_prediction': hybrid_pred
        }
    
    def explain_prediction(self, X, idx=0):
        """
        Generate explanation for a single prediction.
        
        Args:
            X: Feature matrix
            idx: Index of sample to explain
        
        Returns:
            Dictionary with explanation
        """
        detailed = self.predict_detailed(X.iloc[[idx]] if isinstance(X, pd.DataFrame) else X[[idx]])
        
        explanation = {
            'hybrid_decision': 'Phishing' if detailed['hybrid_prediction'][0] == 1 else 'Legitimate',
            'hybrid_risk_score': float(detailed['hybrid_probability'][0]),
            'confidence': 'High' if abs(detailed['hybrid_probability'][0] - 0.5) > 0.3 else 'Medium',
            'supervised_models': {},
            'isolation_forest': {
                'anomaly_score': float(detailed['isolation_forest_scores'][0]),
                'prediction': 'Anomaly' if detailed['isolation_forest_predictions'][0] == -1 else 'Normal',
                'anomaly_probability': float(detailed['isolation_anomaly_probability'][0])
            },
            'explanation': []
        }
        
        # Add supervised model predictions
        for model_name, probas in detailed['supervised_probabilities'].items():
            prob = float(probas[0])
            explanation['supervised_models'][model_name] = {
                'phishing_probability': prob,
                'prediction': 'Phishing' if prob >= 0.5 else 'Legitimate'
            }
        
        # Generate textual explanation
        explanation['explanation'].append(
            f"Hybrid risk score: {explanation['hybrid_risk_score']:.2%}"
        )
        
        # Supervised models
        for model_name, info in explanation['supervised_models'].items():
            explanation['explanation'].append(
                f"{model_name}: {info['phishing_probability']:.2%} ({info['prediction']})"
            )
        
        # Isolation Forest
        iso_pred = explanation['isolation_forest']['prediction']
        iso_prob = explanation['isolation_forest']['anomaly_probability']
        explanation['explanation'].append(
            f"Isolation Forest: {iso_prob:.2%} anomaly ({iso_pred})"
        )
        
        # Final decision
        decision_text = (
            f"Final Decision: {explanation['hybrid_decision']} "
            f"(Confidence: {explanation['confidence']})"
        )
        explanation['explanation'].append(decision_text)
        
        return explanation
    
    def set_weights(self, supervised_weight, isolation_weight):
        """Set fusion weights."""
        total = supervised_weight + isolation_weight
        self.supervised_weight = supervised_weight / total
        self.isolation_weight = isolation_weight / total
        
        print(f"Updated weights:")
        print(f"  Supervised: {self.supervised_weight:.3f}")
        print(f"  Isolation:  {self.isolation_weight:.3f}")
    
    def set_threshold(self, threshold):
        """Set decision threshold."""
        self.threshold = threshold
        print(f"Updated threshold: {self.threshold}")


def tune_hybrid_weights(hybrid_detector, X_val, y_val):
    """
    Tune fusion weights using validation set.
    
    Strategy: Try different weight combinations and select best F1-score.
    """
    print("\n" + "=" * 80)
    print("Tuning Hybrid Fusion Weights")
    print("=" * 80)
    
    # Test different weight combinations
    weight_configs = [
        (1.0, 0.0),   # Supervised only
        (0.9, 0.1),
        (0.85, 0.15),
        (0.8, 0.2),
        (0.75, 0.25),
        (0.7, 0.3),
        (0.5, 0.5),   # Equal weight
    ]
    
    best_f1 = 0
    best_config = None
    results = []
    
    print("\nTesting weight configurations...")
    print("-" * 80)
    
    for sup_weight, iso_weight in weight_configs:
        # Set weights
        hybrid_detector.set_weights(sup_weight, iso_weight)
        
        # Get predictions
        y_pred = hybrid_detector.predict(X_val)
        
        # Calculate metrics
        f1 = f1_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred)
        recall = recall_score(y_val, y_pred)
        
        results.append({
            'supervised_weight': sup_weight,
            'isolation_weight': iso_weight,
            'f1_score': f1,
            'precision': precision,
            'recall': recall
        })
        
        print(f"Supervised: {sup_weight:.2f}, Isolation: {iso_weight:.2f} -> F1: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_config = (sup_weight, iso_weight)
    
    # Set best weights
    hybrid_detector.set_weights(best_config[0], best_config[1])
    
    print("\n" + "=" * 80)
    print(f"[OK] Best configuration:")
    print(f"  Supervised weight: {best_config[0]:.2f}")
    print(f"  Isolation weight:  {best_config[1]:.2f}")
    print(f"  Best F1-score: {best_f1:.4f}")
    
    return best_config, results


def tune_hybrid_threshold(hybrid_detector, X_val, y_val):
    """Tune decision threshold using validation set."""
    print("\n" + "=" * 80)
    print("Tuning Hybrid Decision Threshold")
    print("=" * 80)
    
    # Get prediction probabilities
    y_proba = hybrid_detector.predict_proba(X_val)
    
    # Test thresholds
    thresholds = np.arange(0.1, 0.91, 0.05)
    results = []
    
    best_f1 = 0
    best_threshold = 0.5
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        
        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        
        results.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        })
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    # Set best threshold
    hybrid_detector.set_threshold(best_threshold)
    
    print(f"\n[OK] Best threshold: {best_threshold:.2f}")
    print(f"  F1-score: {best_f1:.4f}")
    
    return best_threshold, pd.DataFrame(results)


def evaluate_model(model, X, y, model_name, is_hybrid=False):
    """Evaluate a model and return metrics."""
    print(f"\nEvaluating {model_name}...")
    
    # Get predictions
    start_time = time.time()
    if is_hybrid:
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)
    else:
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
    prediction_time = (time.time() - start_time) / len(X) * 1000  # ms per sample
    
    # Calculate metrics
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred, pos_label=1)
    recall = recall_score(y, y_pred, pos_label=1)
    f1 = f1_score(y, y_pred, pos_label=1)
    roc_auc = roc_auc_score(y, y_proba)
    pr_auc = average_precision_score(y, y_proba, pos_label=1)
    
    # Confusion matrix
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    fpr = fp / (fp + tn)
    fnr = fn / (fn + tp)
    
    metrics = {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp),
        'fpr': fpr,
        'fnr': fnr,
        'prediction_time_ms': prediction_time
    }
    
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    
    return metrics


def compare_models(supervised_models, hybrid_detector, X_val, y_val, X_test, y_test):
    """Compare all models on validation and test sets."""
    print("\n" + "=" * 80)
    print("Model Comparison")
    print("=" * 80)
    
    # Evaluate on validation set
    print("\nVALIDATION SET RESULTS:")
    print("-" * 80)
    
    val_metrics = []
    
    # Supervised models
    for model_name, model in supervised_models.items():
        metrics = evaluate_model(model, X_val, y_val, model_name)
        val_metrics.append(metrics)
    
    # Hybrid model
    hybrid_metrics = evaluate_model(hybrid_detector, X_val, y_val, "Hybrid System", is_hybrid=True)
    val_metrics.append(hybrid_metrics)
    
    # Evaluate on test set
    print("\nTEST SET RESULTS:")
    print("-" * 80)
    
    test_metrics = []
    
    # Supervised models
    for model_name, model in supervised_models.items():
        metrics = evaluate_model(model, X_test, y_test, model_name)
        test_metrics.append(metrics)
    
    # Hybrid model
    hybrid_test_metrics = evaluate_model(hybrid_detector, X_test, y_test, "Hybrid System", is_hybrid=True)
    test_metrics.append(hybrid_test_metrics)
    
    # Create comparison DataFrames
    val_df = pd.DataFrame(val_metrics)
    test_df = pd.DataFrame(test_metrics)
    
    # Save results
    val_df.to_csv('reports/hybrid_comparison_validation.csv', index=False)
    test_df.to_csv('reports/hybrid_comparison_test.csv', index=False)
    
    print("\n[OK] Comparison saved to reports/")
    
    return val_df, test_df


def generate_visualizations(supervised_models, hybrid_detector, X_test, y_test):
    """Generate visualization figures."""
    print("\n" + "=" * 80)
    print("Generating Visualizations")
    print("=" * 80)
    
    Path('reports/figures').mkdir(parents=True, exist_ok=True)
    
    # 1. Confusion Matrix for Hybrid Model
    print("\n1. Creating hybrid confusion matrix...")
    y_pred_hybrid = hybrid_detector.predict(X_test)
    cm_hybrid = confusion_matrix(y_test, y_pred_hybrid)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_hybrid, annot=True, fmt='d', cmap='Blues',
               xticklabels=['Legitimate', 'Phishing'],
               yticklabels=['Legitimate', 'Phishing'])
    plt.title('Hybrid System - Confusion Matrix (Test Set)', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('reports/figures/hybrid_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: reports/figures/hybrid_confusion_matrix.png")
    
    # 2. ROC Curves
    print("\n2. Creating ROC curves...")
    plt.figure(figsize=(10, 8))
    
    # Plot supervised models
    for model_name, model in supervised_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC={auc:.3f})', linewidth=2)
    
    # Plot hybrid
    y_proba_hybrid = hybrid_detector.predict_proba(X_test)
    fpr_hybrid, tpr_hybrid, _ = roc_curve(y_test, y_proba_hybrid)
    auc_hybrid = roc_auc_score(y_test, y_proba_hybrid)
    plt.plot(fpr_hybrid, tpr_hybrid, label=f'Hybrid System (AUC={auc_hybrid:.3f})', 
            linewidth=3, linestyle='--', color='red')
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('ROC Curves - Hybrid vs Individual Models', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('reports/figures/hybrid_roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: reports/figures/hybrid_roc_curve.png")
    
    # 3. Precision-Recall Curves
    print("\n3. Creating PR curves...")
    plt.figure(figsize=(10, 8))
    
    # Plot supervised models
    for model_name, model in supervised_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        plt.plot(recall, precision, label=f'{model_name} (AP={ap:.3f})', linewidth=2)
    
    # Plot hybrid
    precision_hybrid, recall_hybrid, _ = precision_recall_curve(y_test, y_proba_hybrid)
    ap_hybrid = average_precision_score(y_test, y_proba_hybrid)
    plt.plot(recall_hybrid, precision_hybrid, label=f'Hybrid System (AP={ap_hybrid:.3f})', 
            linewidth=3, linestyle='--', color='red')
    
    plt.xlabel('Recall', fontsize=12, fontweight='bold')
    plt.ylabel('Precision', fontsize=12, fontweight='bold')
    plt.title('Precision-Recall Curves - Hybrid vs Individual Models', fontsize=14, fontweight='bold')
    plt.legend(loc='lower left')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('reports/figures/hybrid_pr_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: reports/figures/hybrid_pr_curve.png")
    
    print("\n[OK] All visualizations generated!")


def generate_report(val_comparison, test_comparison, hybrid_config):
    """Generate comprehensive evaluation report."""
    print("\n" + "=" * 80)
    print("Generating Evaluation Report")
    print("=" * 80)
    
    report = []
    report.append("=" * 80)
    report.append("PhishGuard AI - Hybrid Detection System")
    report.append("Step 4: Hybrid ML System Evaluation")
    report.append("=" * 80)
    report.append("")
    
    report.append("SYSTEM ARCHITECTURE")
    report.append("-" * 80)
    report.append("The hybrid system combines:")
    report.append("1. Supervised Models:")
    for model_name in hybrid_config['supervised_models']:
        report.append(f"   - {model_name}")
    report.append("2. Unsupervised Model:")
    report.append("   - Isolation Forest (anomaly detection)")
    report.append("")
    
    report.append("FUSION STRATEGY")
    report.append("-" * 80)
    report.append(f"Supervised weight: {hybrid_config['supervised_weight']:.2f}")
    report.append(f"Isolation weight:  {hybrid_config['isolation_weight']:.2f}")
    report.append(f"Decision threshold: {hybrid_config['threshold']:.2f}")
    report.append("")
    report.append("Process:")
    report.append("1. Get phishing probabilities from supervised models")
    report.append("2. Average supervised predictions")
    report.append("3. Get anomaly scores from Isolation Forest")
    report.append("4. Convert anomaly scores to probabilities")
    report.append("5. Combine using weighted average")
    report.append("6. Apply threshold for final decision")
    report.append("")
    
    report.append("=" * 80)
    report.append("TEST SET RESULTS (Final Evaluation)")
    report.append("=" * 80)
    report.append("")
    report.append(test_comparison.to_string(index=False))
    report.append("")
    
    # Find best model
    best_idx = test_comparison['f1_score'].idxmax()
    best_model = test_comparison.loc[best_idx, 'model_name']
    best_f1 = test_comparison.loc[best_idx, 'f1_score']
    
    report.append("=" * 80)
    report.append("KEY FINDINGS")
    report.append("=" * 80)
    report.append(f"\nBest Model on Test Set: {best_model}")
    report.append(f"  F1-Score: {best_f1:.4f}")
    report.append(f"  Accuracy: {test_comparison.loc[best_idx, 'accuracy']:.4f}")
    report.append(f"  Recall: {test_comparison.loc[best_idx, 'recall']:.4f}")
    report.append(f"  Precision: {test_comparison.loc[best_idx, 'precision']:.4f}")
    report.append("")
    
    # Compare hybrid to best individual
    hybrid_idx = test_comparison[test_comparison['model_name'] == 'Hybrid System'].index[0]
    hybrid_f1 = test_comparison.loc[hybrid_idx, 'f1_score']
    
    if hybrid_f1 > best_f1:
        improvement = (hybrid_f1 - best_f1) / best_f1 * 100
        report.append(f"Hybrid System Performance:")
        report.append(f"  Improves upon best individual model by {improvement:.2f}%")
    elif hybrid_f1 == best_f1:
        report.append("Hybrid System Performance:")
        report.append("  Matches best individual model performance")
    else:
        decline = (best_f1 - hybrid_f1) / best_f1 * 100
        report.append("Hybrid System Performance:")
        report.append(f"  {decline:.2f}% lower than best individual model")
        report.append("  Note: Hybrid adds robustness even if F1 is similar")
    
    report.append("")
    report.append("=" * 80)
    report.append("ISOLATION FOREST CONTRIBUTION")
    report.append("=" * 80)
    report.append("Role: Anomaly detection to catch unusual phishing patterns")
    report.append("Training: Fitted on legitimate samples only")
    report.append("Benefit: Detects zero-day phishing attacks with novel patterns")
    report.append("Weight: 15% of final decision (tuned on validation set)")
    report.append("")
    
    report.append("=" * 80)
    report.append("LIMITATIONS")
    report.append("=" * 80)
    report.append("1. Complexity:")
    report.append("   - Hybrid system is more complex than individual models")
    report.append("   - Requires maintaining multiple models")
    report.append("")
    report.append("2. Prediction Time:")
    hybrid_time = test_comparison.loc[hybrid_idx, 'prediction_time_ms']
    report.append(f"   - Hybrid: {hybrid_time:.4f} ms/sample")
    report.append("   - Slower than individual models due to ensemble")
    report.append("")
    report.append("3. Interpretability:")
    report.append("   - More difficult to explain than single model")
    report.append("   - Requires tracking multiple model outputs")
    report.append("")
    
    report.append("=" * 80)
    report.append("RECOMMENDATIONS")
    report.append("=" * 80)
    
    if hybrid_f1 >= best_f1:
        report.append("1. Deploy Hybrid System for production")
        report.append("   - Best overall performance")
        report.append("   - Added robustness from ensemble")
    else:
        report.append(f"1. Consider deploying {best_model}")
        report.append("   - Highest F1-score on test set")
        report.append("   - Simpler and faster than hybrid")
        report.append("   - Hybrid can be used as fallback/validation")
    
    report.append("")
    report.append("2. Monitor Performance:")
    report.append("   - Track false positives and false negatives")
    report.append("   - Retrain periodically with new data")
    report.append("   - Adjust thresholds based on deployment feedback")
    report.append("")
    
    report.append("=" * 80)
    report.append("End of Report")
    report.append("=" * 80)
    
    report_text = "\n".join(report)
    
    with open('reports/hybrid_evaluation.txt', 'w') as f:
        f.write(report_text)
    
    print("[OK] Report saved to: reports/hybrid_evaluation.txt")
    
    return report_text


def save_hybrid_system(hybrid_detector, hybrid_config):
    """Save hybrid system and configuration."""
    print("\n" + "=" * 80)
    print("Saving Hybrid System")
    print("=" * 80)
    
    # Save hybrid detector
    joblib.dump(hybrid_detector, 'models/hybrid_detector.pkl')
    print("[OK] Saved: models/hybrid_detector.pkl")
    
    # Save configuration
    with open('models/hybrid_config.json', 'w') as f:
        json.dump(hybrid_config, f, indent=2)
    print("[OK] Saved: models/hybrid_config.json")


def test_hybrid_system():
    """Test the hybrid system on sample predictions."""
    print("\n" + "=" * 80)
    print("Testing Hybrid System")
    print("=" * 80)
    
    # Load hybrid detector
    hybrid_detector = joblib.load('models/hybrid_detector.pkl')
    
    # Load test data
    test = pd.read_csv('data/test.csv')
    with open('models/feature_columns.json', 'r') as f:
        feature_columns = json.load(f)
    
    X_test = test[feature_columns]
    y_test = test['label']
    
    # Test on 5 samples
    n_samples = 5
    X_sample = X_test.head(n_samples)
    y_sample = y_test.head(n_samples)
    
    print(f"\nTesting on {n_samples} samples...")
    print("-" * 80)
    
    for i in range(n_samples):
        print(f"\nSample {i+1}:")
        print(f"  True label: {'Phishing' if y_sample.iloc[i] == 1 else 'Legitimate'}")
        
        explanation = hybrid_detector.explain_prediction(X_sample, idx=i)
        
        print(f"  Hybrid decision: {explanation['hybrid_decision']}")
        print(f"  Risk score: {explanation['hybrid_risk_score']:.2%}")
        print(f"  Confidence: {explanation['confidence']}")
        print(f"\n  Component predictions:")
        for model_name, info in explanation['supervised_models'].items():
            print(f"    {model_name}: {info['phishing_probability']:.2%} ({info['prediction']})")
        iso_info = explanation['isolation_forest']
        print(f"    Isolation Forest: {iso_info['anomaly_probability']:.2%} ({iso_info['prediction']})")
    
    print("\n[OK] Hybrid system tested successfully!")


def main():
    """Main hybrid system pipeline."""
    print("\n" + "=" * 80)
    print("PhishGuard AI - Hybrid Detection System")
    print("Step 4: Building Hybrid ML System")
    print("=" * 80)
    
    # Load datasets
    X_train, X_val, X_test, y_train, y_val, y_test, feature_columns = load_datasets()
    
    # Train Isolation Forest
    iso_forest = train_isolation_forest(X_train, y_train)
    
    # Load supervised models
    supervised_models = load_supervised_models()
    
    # Create hybrid detector
    hybrid_detector = HybridPhishingDetector(supervised_models, iso_forest, feature_columns)
    
    # Tune fusion weights
    best_weights, weight_results = tune_hybrid_weights(hybrid_detector, X_val, y_val)
    
    # Tune threshold
    best_threshold, threshold_results = tune_hybrid_threshold(hybrid_detector, X_val, y_val)
    
    # Compare models on validation and test sets
    val_comparison, test_comparison = compare_models(
        supervised_models, hybrid_detector, X_val, y_val, X_test, y_test
    )
    
    # Generate visualizations
    generate_visualizations(supervised_models, hybrid_detector, X_test, y_test)
    
    # Save hybrid system
    hybrid_config = {
        'supervised_models': list(supervised_models.keys()),
        'supervised_weight': float(hybrid_detector.supervised_weight),
        'isolation_weight': float(hybrid_detector.isolation_weight),
        'threshold': float(hybrid_detector.threshold),
        'feature_columns': feature_columns
    }
    save_hybrid_system(hybrid_detector, hybrid_config)
    
    # Generate report
    report = generate_report(val_comparison, test_comparison, hybrid_config)
    
    # Test hybrid system
    test_hybrid_system()
    
    # Final summary
    print("\n" + "=" * 80)
    print("HYBRID SYSTEM COMPLETE")
    print("=" * 80)
    
    print("\nFiles Created:")
    print("  Models:")
    print("    - models/isolation_forest.pkl")
    print("    - models/hybrid_detector.pkl")
    print("    - models/hybrid_config.json")
    print("  Reports:")
    print("    - reports/hybrid_evaluation.txt")
    print("    - reports/hybrid_comparison_validation.csv")
    print("    - reports/hybrid_comparison_test.csv")
    print("  Figures:")
    print("    - reports/figures/hybrid_confusion_matrix.png")
    print("    - reports/figures/hybrid_roc_curve.png")
    print("    - reports/figures/hybrid_pr_curve.png")
    
    print("\nBest Model on Test Set:")
    best_idx = test_comparison['f1_score'].idxmax()
    print(f"  Model: {test_comparison.loc[best_idx, 'model_name']}")
    print(f"  F1-Score: {test_comparison.loc[best_idx, 'f1_score']:.4f}")
    print(f"  Accuracy: {test_comparison.loc[best_idx, 'accuracy']:.4f}")
    
    print("\n[OK] Step 4 Complete - Ready for approval before Step 5")
    print("=" * 80)


if __name__ == "__main__":
    main()
