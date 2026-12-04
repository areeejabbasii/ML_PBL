"""
PhishGuard AI - Comprehensive Testing and Evaluation

Tests the improved phishing detection system on:
1. Problematic URLs (false negatives from original model)
2. Edge cases and tricky examples
3. Real-world phishing patterns
4. Performance comparison with original model

Author: Senior ML Engineer - PhishGuard AI Team
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from pathlib import Path
import sys
import time
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Import feature extraction and explainers
sys.path.append('src')
from improved_feature_extraction import extract_enhanced_url_features
from shap_explanations import PhishGuardExplainer

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class ComprehensiveTester:
    """Comprehensive testing framework for PhishGuard AI."""
    
    def __init__(self):
        """Initialize tester with old and improved models."""
        self.results = {}
        self.test_cases = self._load_test_cases()
        
        # Try to load old model
        self.old_model = None
        self.old_features = None
        try:
            self.old_model = joblib.load('models/random_forest.pkl')
            with open('models/feature_columns.json', 'r') as f:
                self.old_features = json.load(f)
            print("✓ Loaded original model")
        except:
            print("[WARNING] Could not load original model")
        
        # Try to load improved model
        self.improved_model = None
        self.improved_features = None
        try:
            improved_dir = Path("models/improved")
            self.improved_model = joblib.load(improved_dir / "random_forest_improved.pkl")
            with open(improved_dir / "feature_columns_improved.json", 'r') as f:
                self.improved_features = json.load(f)
            print("✓ Loaded improved model")
        except:
            print("[WARNING] Could not load improved model")
    
    def _load_test_cases(self) -> list:
        """Load comprehensive test cases."""
        return [
            # Original problematic case
            {
                'url': 'http://paypal-secure-login.example.com',
                'expected': 'PHISHING',
                'category': 'brand_impersonation',
                'description': 'PayPal brand with secure login keywords'
            },
            
            # More brand impersonation cases
            {
                'url': 'http://amazon-account-verify.secure-login.co',
                'expected': 'PHISHING',
                'category': 'brand_impersonation',
                'description': 'Amazon with verification keywords'
            },
            {
                'url': 'http://ebay-update-payment.info',
                'expected': 'PHISHING',
                'category': 'brand_impersonation',
                'description': 'eBay with payment update'
            },
            {
                'url': 'http://apple-icloud-recovery.com',
                'expected': 'PHISHING',
                'category': 'brand_impersonation',
                'description': 'Apple iCloud recovery'
            },
            
            # Legitimate URLs that might be tricky
            {
                'url': 'https://www.paypal.com',
                'expected': 'LEGITIMATE',
                'category': 'legitimate_brand',
                'description': 'Legitimate PayPal site'
            },
            {
                'url': 'https://login.amazon.com',
                'expected': 'LEGITIMATE',
                'category': 'legitimate_brand',
                'description': 'Legitimate Amazon login'
            },
            {
                'url': 'https://accounts.google.com',
                'expected': 'LEGITIMATE',
                'category': 'legitimate_brand',
                'description': 'Legitimate Google accounts'
            },
            
            # Suspicious patterns without brands
            {
                'url': 'http://secure-login-banking.xyz',
                'expected': 'PHISHING',
                'category': 'suspicious_pattern',
                'description': 'Banking keywords without specific brand'
            },
            {
                'url': 'http://update-your-password-now.tk',
                'expected': 'PHISHING',
                'category': 'suspicious_pattern',
                'description': 'Urgent password update'
            },
            {
                'url': 'http://free-prize-winner-claim.ga',
                'expected': 'PHISHING',
                'category': 'suspicious_pattern',
                'description': 'Free prize winner claim'
            },
            
            # URLs with IP addresses
            {
                'url': 'http://192.168.1.1/login',
                'expected': 'PHISHING',
                'category': 'ip_address',
                'description': 'IP address with login'
            },
            {
                'url': 'http://10.0.0.1/admin',
                'expected': 'PHISHING',
                'category': 'ip_address',
                'description': 'IP address with admin'
            },
            
            # URL shorteners
            {
                'url': 'http://bit.ly/amazon-login',
                'expected': 'PHISHING',
                'category': 'url_shortener',
                'description': 'URL shortener with brand'
            },
            {
                'url': 'http://tinyurl.com/bank-update',
                'expected': 'PHISHING',
                'category': 'url_shortener',
                'description': 'URL shortener with banking'
            },
            
            # Subdomain attacks
            {
                'url': 'http://paypal.com.secure-login.update-account.com',
                'expected': 'PHISHING',
                'category': 'subdomain_attack',
                'description': 'Brand in subdomain path'
            },
            {
                'url': 'http://www.amazon.com.secure-verify.cf',
                'expected': 'PHISHING',
                'category': 'subdomain_attack',
                'description': 'Nested subdomain attack'
            },
            
            # Encoding and obfuscation
            {
                'url': 'http://payp%61l-secure-login.com',
                'expected': 'PHISHING',
                'category': 'obfuscation',
                'description': 'URL encoding obfuscation'
            },
            {
                'url': 'http://paypal-secure-login.com@phishing-site.com',
                'expected': 'PHISHING',
                'category': 'obfuscation',
                'description': '@ symbol obfuscation'
            },
            
            # Legitimate but tricky
            {
                'url': 'https://secure.login.example.com',
                'expected': 'LEGITIMATE',
                'category': 'legitimate_tricky',
                'description': 'Legitimate secure login (example)'
            },
            {
                'url': 'https://update.example.org',
                'expected': 'LEGITIMATE',
                'category': 'legitimate_tricky',
                'description': 'Legitimate update (example)'
            }
        ]
    
    def extract_features(self, url: str, use_improved: bool = True) -> pd.DataFrame:
        """
        Extract features for a URL.
        
        Args:
            url: URL string
            use_improved: Whether to use improved features
            
        Returns:
            DataFrame with features
        """
        if use_improved:
            features = extract_enhanced_url_features(url)
            feature_columns = self.improved_features
        else:
            # Use base features for old model
            from feature_extraction import extract_url_features
            features = extract_url_features(url)
            feature_columns = self.old_features
        
        features_df = pd.DataFrame([features])
        
        # Ensure all expected features are present
        for col in feature_columns:
            if col not in features_df.columns:
                features_df[col] = 0
        
        # Reorder columns
        features_df = features_df[feature_columns]
        
        return features_df
    
    def predict_with_model(self, url: str, model, feature_columns, 
                          threshold: float = 0.5) -> dict:
        """
        Make prediction with a specific model.
        
        Args:
            url: URL string
            model: Trained model
            feature_columns: List of feature names
            threshold: Classification threshold
            
        Returns:
            Dictionary with prediction results
        """
        # Determine if we need improved features
        use_improved = (feature_columns == self.improved_features)
        features_df = self.extract_features(url, use_improved)
        
        # Make prediction
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features_df)[0]
            prediction = 1 if proba[1] >= threshold else 0
            confidence = proba[prediction]
        else:
            prediction = model.predict(features_df)[0]
            proba = [1 - prediction, prediction]
            confidence = 0.5
        
        return {
            'prediction': prediction,
            'prediction_label': 'PHISHING' if prediction == 1 else 'LEGITIMATE',
            'probability_phishing': float(proba[1]),
            'probability_legitimate': float(proba[0]),
            'confidence': float(confidence),
            'threshold': threshold
        }
    
    def run_comprehensive_tests(self):
        """Run comprehensive tests on all test cases."""
        print("=" * 80)
        print("COMPREHENSIVE PHISHING DETECTION TESTS")
        print("=" * 80)
        
        if self.old_model is None or self.improved_model is None:
            print("[ERROR] Models not loaded. Cannot run tests.")
            return
        
        results = []
        
        for i, test_case in enumerate(self.test_cases, 1):
            print(f"\n{'='*60}")
            print(f"Test {i}/{len(self.test_cases)}: {test_case['category']}")
            print(f"URL: {test_case['url']}")
            print(f"Expected: {test_case['expected']}")
            print(f"Description: {test_case['description']}")
            print('-' * 60)
            
            # Get predictions from both models
            old_prediction = self.predict_with_model(
                test_case['url'], self.old_model, self.old_features
            )
            
            improved_prediction = self.predict_with_model(
                test_case['url'], self.improved_model, self.improved_features
            )
            
            # Determine correctness
            old_correct = (old_prediction['prediction_label'] == test_case['expected'])
            improved_correct = (improved_prediction['prediction_label'] == test_case['expected'])
            
            # Determine improvement
            improvement = "SAME"
            if not old_correct and improved_correct:
                improvement = "IMPROVED"
            elif old_correct and not improved_correct:
                improvement = "REGRESSION"
            elif old_correct and improved_correct:
                if abs(improved_prediction['probability_phishing'] - 
                      (1 if test_case['expected'] == 'PHISHING' else 0)) < \
                   abs(old_prediction['probability_phishing'] - 
                      (1 if test_case['expected'] == 'PHISHING' else 0)):
                    improvement = "BETTER_CONFIDENCE"
            
            # Print results
            print(f"Original Model: {old_prediction['prediction_label']} "
                  f"(phishing prob: {old_prediction['probability_phishing']:.2%})")
            print(f"Improved Model: {improved_prediction['prediction_label']} "
                  f"(phishing prob: {improved_prediction['probability_phishing']:.2%})")
            print(f"Status: Original {'✓' if old_correct else '✗'} | "
                  f"Improved {'✓' if improved_correct else '✗'} | {improvement}")
            
            # Store results
            result = {
                'test_id': i,
                'url': test_case['url'],
                'expected': test_case['expected'],
                'category': test_case['category'],
                'description': test_case['description'],
                
                'old_prediction': old_prediction['prediction_label'],
                'old_phishing_prob': old_prediction['probability_phishing'],
                'old_correct': old_correct,
                
                'improved_prediction': improved_prediction['prediction_label'],
                'improved_phishing_prob': improved_prediction['probability_phishing'],
                'improved_correct': improved_correct,
                
                'improvement': improvement
            }
            
            results.append(result)
        
        # Store all results
        self.results = results
        
        # Generate summary
        self._generate_summary()
        
        # Save detailed results
        self._save_results()
        
        return results
    
    def _generate_summary(self):
        """Generate test summary."""
        print("\n" + "=" * 80)
        print("TEST SUMMARY")
        print("=" * 80)
        
        df = pd.DataFrame(self.results)
        
        # Overall accuracy
        old_accuracy = df['old_correct'].mean()
        improved_accuracy = df['improved_correct'].mean()
        
        print(f"\nOverall Accuracy:")
        print(f"  Original Model:  {old_accuracy:.1%} ({df['old_correct'].sum()}/{len(df)})")
        print(f"  Improved Model:  {improved_accuracy:.1%} ({df['improved_correct'].sum()}/{len(df)})")
        print(f"  Improvement:     {(improved_accuracy - old_accuracy):+.1%}")
        
        # Accuracy by category
        print(f"\nAccuracy by Category:")
        for category in df['category'].unique():
            cat_df = df[df['category'] == category]
            old_acc = cat_df['old_correct'].mean()
            improved_acc = cat_df['improved_correct'].mean()
            
            print(f"\n  {category.upper()}:")
            print(f"    Original: {old_acc:.1%} ({cat_df['old_correct'].sum()}/{len(cat_df)})")
            print(f"    Improved: {improved_acc:.1%} ({cat_df['improved_correct'].sum()}/{len(cat_df)})")
        
        # Improvement analysis
        improvements = df['improvement'].value_counts()
        print(f"\nImprovement Analysis:")
        for imp_type, count in improvements.items():
            print(f"  {imp_type}: {count} tests")
        
        # Problematic URLs analysis
        print(f"\nProblematic URLs (Original Model Wrong):")
        problematic = df[~df['old_correct']]
        for _, row in problematic.iterrows():
            print(f"  - {row['url'][:50]}...")
            print(f"    Expected: {row['expected']}, Got: {row['old_prediction']}")
            print(f"    Improved: {row['improved_prediction']} ({row['improvement']})")
        
        # Regressions analysis
        print(f"\nRegressions (Improved Model Worse):")
        regressions = df[df['improvement'] == 'REGRESSION']
        for _, row in regressions.iterrows():
            print(f"  - {row['url'][:50]}...")
            print(f"    Expected: {row['expected']}")
            print(f"    Original: {row['old_prediction']} ({row['old_phishing_prob']:.1%})")
            print(f"    Improved: {row['improved_prediction']} ({row['improved_phishing_prob']:.1%})")
    
    def _save_results(self):
        """Save test results to files."""
        # Create reports directory if needed
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        
        # Save detailed results
        df = pd.DataFrame(self.results)
        df.to_csv(reports_dir / "comprehensive_test_results.csv", index=False)
        print(f"\n✓ Detailed results saved to: reports/comprehensive_test_results.csv")
        
        # Save summary
        summary = {
            'test_date': time.strftime("%Y-%m-%d %H:%M:%S"),
            'total_tests': len(df),
            'old_accuracy': float(df['old_correct'].mean()),
            'improved_accuracy': float(df['improved_correct'].mean()),
            'accuracy_improvement': float(df['improved_correct'].mean() - df['old_correct'].mean()),
            'improvement_breakdown': df['improvement'].value_counts().to_dict(),
            'category_accuracy': {}
        }
        
        for category in df['category'].unique():
            cat_df = df[df['category'] == category]
            summary['category_accuracy'][category] = {
                'old_accuracy': float(cat_df['old_correct'].mean()),
                'improved_accuracy': float(cat_df['improved_correct'].mean()),
                'count': int(len(cat_df))
            }
        
        with open(reports_dir / "test_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"✓ Summary saved to: reports/test_summary.json")
        
        # Create visualizations
        self._create_visualizations(df, reports_dir)
    
    def _create_visualizations(self, df: pd.DataFrame, reports_dir: Path):
        """Create visualization of test results."""
        try:
            # Figure 1: Accuracy comparison
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # Overall accuracy
            old_acc = df['old_correct'].mean()
            improved_acc = df['improved_correct'].mean()
            
            axes[0, 0].bar(['Original', 'Improved'], [old_acc, improved_acc], 
                          color=['lightcoral', 'lightgreen'])
            axes[0, 0].set_ylim(0, 1)
            axes[0, 0].set_ylabel('Accuracy')
            axes[0, 0].set_title('Overall Accuracy Comparison')
            axes[0, 0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
            
            # Add value labels
            for i, v in enumerate([old_acc, improved_acc]):
                axes[0, 0].text(i, v + 0.02, f'{v:.1%}', 
                               ha='center', va='bottom', fontweight='bold')
            
            # Improvement breakdown
            improvement_counts = df['improvement'].value_counts()
            axes[0, 1].pie(improvement_counts.values, labels=improvement_counts.index,
                          autopct='%1.1f%%', startangle=90)
            axes[0, 1].set_title('Improvement Breakdown')
            
            # Accuracy by category
            categories = sorted(df['category'].unique())
            old_acc_by_cat = []
            improved_acc_by_cat = []
            
            for category in categories:
                cat_df = df[df['category'] == category]
                old_acc_by_cat.append(cat_df['old_correct'].mean())
                improved_acc_by_cat.append(cat_df['improved_correct'].mean())
            
            x = np.arange(len(categories))
            width = 0.35
            
            axes[1, 0].bar(x - width/2, old_acc_by_cat, width, label='Original', color='lightcoral')
            axes[1, 0].bar(x + width/2, improved_acc_by_cat, width, label='Improved', color='lightgreen')
            axes[1, 0].set_xlabel('Category')
            axes[1, 0].set_ylabel('Accuracy')
            axes[1, 0].set_title('Accuracy by Category')
            axes[1, 0].set_xticks(x)
            axes[1, 0].set_xticklabels(categories, rotation=45, ha='right')
            axes[1, 0].legend()
            axes[1, 0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
            
            # Confidence comparison for phishing URLs
            phishing_tests = df[df['expected'] == 'PHISHING']
            if len(phishing_tests) > 0:
                axes[1, 1].scatter(phishing_tests['old_phishing_prob'], 
                                  phishing_tests['improved_phishing_prob'],
                                  alpha=0.6, s=50)
                axes[1, 1].plot([0, 1], [0, 1], 'r--', alpha=0.5)
                axes[1, 1].set_xlabel('Original Model Phishing Probability')
                axes[1, 1].set_ylabel('Improved Model Phishing Probability')
                axes[1, 1].set_title('Phishing Probability Comparison')
                axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(reports_dir / "test_results_visualization.png", dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"✓ Visualizations saved to: reports/test_results_visualization.png")
            
        except Exception as e:
            print(f"[WARNING] Visualization failed: {e}")
    
    def analyze_feature_improvements(self):
        """Analyze how features improved detection."""
        print("\n" + "=" * 80)
        print("FEATURE IMPROVEMENT ANALYSIS")
        print("=" * 80)
        
        if self.improved_model is None:
            print("[ERROR] Improved model not loaded")
            return
        
        # Get feature importance from improved model
        if hasattr(self.improved_model, 'feature_importances_'):
            importances = self.improved_model.feature_importances_
            importance_df = pd.DataFrame({
                'feature': self.improved_features,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print("\nTop 20 Features in Improved Model:")
            print("-" * 60)
            for idx, row in importance_df.head(20).iterrows():
                print(f"{row['feature']:40} {row['importance']:.6f}")
            
            # Identify new important features
            print("\nNew Important Features (Enhanced Engineering):")
            enhanced_features = [
                'has_brand_in_subdomain', 'has_brand_with_suspicious_keyword',
                'enhanced_risk_score', 'suspicious_subdomain_patterns',
                'brand_keyword_count', 'has_brand_in_path',
                'kw_auth_count', 'kw_security_count', 'kw_financial_count',
                'high_risk_keyword_combinations', 'risk_factors_count'
            ]
            
            for feature in enhanced_features:
                if feature in importance_df['feature'].values:
                    imp = importance_df.loc[importance_df['feature'] == feature, 'importance'].values[0]
                    rank = importance_df[importance_df['feature'] == feature].index[0] + 1
                    print(f"  {feature:40} importance: {imp:.6f} (rank: {rank}/{len(importance_df)})")
            
            # Save feature importance
            importance_df.to_csv('reports/improved_feature_importance.csv', index=False)
            print(f"\n✓ Feature importance saved to: reports/improved_feature_importance.csv")
        
        # Analyze specific test cases
        print("\n" + "=" * 80)
        print("CASE STUDY: paypal-secure-login.example.com")
        print("=" * 80)
        
        url = 'http://paypal-secure-login.example.com'
        
        # Extract features for both models
        old_features = self.extract_features(url, use_improved=False)
        improved_features = self.extract_features(url, use_improved=True)
        
        print(f"\nKey Feature Differences:")
        print("-" * 60)
        
        key_features = [
            'is_https', 'suspicious_keyword_count', 'num_subdomains',
            'has_brand_in_subdomain', 'has_brand_with_suspicious_keyword',
            'enhanced_risk_score', 'suspicious_subdomain_patterns',
            'brand_keyword_count', 'has_suspicious_tld'
        ]
        
        for feature in key_features:
            old_val = old_features[feature].values[0] if feature in old_features.columns else 'N/A'
            improved_val = improved_features[feature].values[0] if feature in improved_features.columns else 'N/A'
            
            if feature in improved_features.columns:
                print(f"{feature:35} Original: {old_val:8} Improved: {improved_val:8}")


def main():
    """Main testing function."""
    print("=" * 80)
    print("PHISHGUARD AI - COMPREHENSIVE TESTING")
    print("=" * 80)
    
    # Initialize tester
    tester = ComprehensiveTester()
    
    # Run comprehensive tests
    results = tester.run_comprehensive_tests()
    
    # Analyze feature improvements
    tester.analyze_feature_improvements()
    
    # Generate SHAP explanations for key cases
    print("\n" + "=" * 80)
    print("SHAP EXPLANATIONS FOR KEY CASES")
    print("=" * 80)
    
    try:
        explainer = PhishGuardExplainer(model_type='random_forest')
        
        # Explain key problematic URL
        print("\n1. Original Problematic Case:")
        url1 = 'http://paypal-secure-login.example.com'
        exp1 = explainer.explain_prediction(url1, top_features=8)
        print(f"   URL: {url1}")
        print(f"   Prediction: {exp1['prediction']} ({exp1['phishing_probability']:.1%})")
        if exp1['top_features']:
            print("   Key factors:")
            for feat in exp1['top_features'][:4]:
                if 'shap_value' in feat:
                    direction = "increases" if feat['shap_value'] > 0 else "decreases"
                    print(f"     - {feat['feature']}: {direction} risk")
        
        # Explain a regression case (if any)
        df = pd.DataFrame(tester.results)
        regressions = df[df['improvement'] == 'REGRESSION']
        if len(regressions) > 0:
            print("\n2. Regression Case Analysis:")
            url2 = regressions.iloc[0]['url']
            exp2 = explainer.explain_prediction(url2, top_features=6)
            print(f"   URL: {url2}")
            print(f"   Expected: {regressions.iloc[0]['expected']}")
            print(f"   Prediction: {exp2['prediction']} ({exp2['phishing_probability']:.1%})")
            if exp2['top_features']:
                print("   Key factors:")
                for feat in exp2['top_features'][:3]:
                    if 'shap_value' in feat:
                        direction = "increases" if feat['shap_value'] > 0 else "decreases"
                        print(f"     - {feat['feature']}: {direction} risk")
    
    except Exception as e:
        print(f"[WARNING] SHAP explanations failed: {e}")
    
    print("\n" + "=" * 80)
    print("TESTING COMPLETE!")
    print("=" * 80)
    
    # Final recommendations
    print("\nRECOMMENDATIONS:")
    print("1. Review regression cases to understand why performance decreased")
    print("2. Consider adding more training examples for edge cases")
    print("3. Fine-tune thresholds based on false positive/false negative tradeoffs")
    print("4. Monitor model performance on new phishing patterns")
    print("5. Regularly update the brand keywords list")


if __name__ == "__main__":
    main()
