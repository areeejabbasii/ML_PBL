"""
PhishGuard AI - Execute EDA and Generate Reports
This script performs all EDA steps and generates reports
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
from pathlib import Path

# Configure settings
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', lambda x: '%.4f' % x)

print("=" * 80)
print("PhishGuard AI - Exploratory Data Analysis")
print("=" * 80)

# Load dataset
print("\n[1/10] Loading dataset...")
dataset_path = 'data/PhiUSIIL_Phishing_URL_Dataset.csv'
if not os.path.exists(dataset_path):
    # Try alternative path
    dataset_path = '../PhiUSIIL_Phishing_URL_Dataset.csv'
df = pd.read_csv(dataset_path)
print(f"✓ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]:,} columns")
print(f"✓ Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# Identify target column
print("\n[2/10] Identifying target column...")
target_column = 'label' if 'label' in df.columns else df.columns[-1]
print(f"✓ Target column: '{target_column}'")

# Separate features
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if target_column in numerical_cols:
    numerical_cols.remove(target_column)
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

print(f"✓ Numerical features: {len(numerical_cols)}")
print(f"✓ Categorical features: {len(categorical_cols)}")

# Missing values analysis
print("\n[3/10] Analyzing missing values...")
missing_df = pd.DataFrame({
    'Column': df.columns,
    'Missing_Count': df.isnull().sum().values,
    'Missing_Percentage': (df.isnull().sum().values / len(df) * 100).round(2)
})
missing_df = missing_df.sort_values('Missing_Count', ascending=False)
os.makedirs('reports', exist_ok=True)
missing_df.to_csv('reports/missing_values.csv', index=False)
print(f"✓ Total missing values: {df.isnull().sum().sum():,}")
print(f"✓ Saved: reports/missing_values.csv")

# Duplicate analysis
print("\n[4/10] Checking for duplicates...")
duplicate_count = df.duplicated().sum()
duplicate_percentage = (duplicate_count / len(df) * 100)
print(f"✓ Duplicate rows: {duplicate_count:,} ({duplicate_percentage:.2f}%)")

# Class distribution
print("\n[5/10] Analyzing class distribution...")
class_dist = df[target_column].value_counts().sort_index()
class_pct = df[target_column].value_counts(normalize=True).sort_index() * 100

class_df = pd.DataFrame({
    'Class': class_dist.index,
    'Count': class_dist.values,
    'Percentage': class_pct.values.round(2)
})
class_df['Label'] = class_df['Class'].map({0: 'Legitimate', 1: 'Phishing'})
class_df.to_csv('reports/class_distribution.csv', index=False)

if len(class_dist) == 2:
    imbalance_ratio = class_dist.max() / class_dist.min()
    print(f"✓ Class 0 (Legitimate): {class_dist[0]:,} ({class_pct[0]:.2f}%)")
    print(f"✓ Class 1 (Phishing): {class_dist[1]:,} ({class_pct[1]:.2f}%)")
    print(f"✓ Imbalance ratio: {imbalance_ratio:.2f}:1")
else:
    print(f"✓ Classes: {len(class_dist)}")

print(f"✓ Saved: reports/class_distribution.csv")

# Descriptive statistics
print("\n[6/10] Computing descriptive statistics...")
stats = df[numerical_cols].describe().T
stats['variance'] = df[numerical_cols].var()
stats['skewness'] = df[numerical_cols].skew()
stats['kurtosis'] = df[numerical_cols].kurtosis()
stats.to_csv('reports/feature_summary.csv')
print(f"✓ Saved: reports/feature_summary.csv")

# Correlation analysis
print("\n[7/10] Computing correlations...")
corr_features = numerical_cols + [target_column]
correlation_matrix = df[corr_features].corr()
target_corr = correlation_matrix[target_column].abs().sort_values(ascending=False)

print(f"✓ Top 5 features correlated with target:")
for idx, (feat, corr_val) in enumerate(list(target_corr.items())[1:6], 1):
    print(f"   {idx}. {feat}: {corr_val:.4f}")

# Visualization 1: Class distribution
print("\n[8/10] Creating visualizations...")
print("   • Class distribution...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

class_labels = ['Legitimate', 'Phishing']
colors = ['#2ecc71', '#e74c3c']

axes[0].bar(class_labels, class_dist.values, color=colors, alpha=0.8, edgecolor='black')
axes[0].set_title('Class Distribution (Count)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Number of Samples', fontsize=12)
axes[0].set_xlabel('Class', fontsize=12)
axes[0].grid(axis='y', alpha=0.3)

for i, v in enumerate(class_dist.values):
    axes[0].text(i, v + 1000, f'{v:,}', ha='center', fontweight='bold')

axes[1].pie(class_dist.values, labels=class_labels, colors=colors, autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
axes[1].set_title('Class Distribution (Percentage)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('reports/class_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/class_distribution.png")

# Visualization 2: Correlation heatmap (top features)
print("   • Correlation heatmap...")
top_n = 20
top_corr_features = target_corr.head(top_n + 1).index.tolist()
top_corr_matrix = df[top_corr_features].corr()

plt.figure(figsize=(14, 12))
sns.heatmap(top_corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            linewidths=1, cbar_kws={'label': 'Correlation Coefficient'})
plt.title(f'Top {top_n} Features Correlation with Target', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/correlation_heatmap_top.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/correlation_heatmap_top.png")

# Visualization 3: Feature distributions
print("   • Feature distributions...")
features_to_plot = numerical_cols[:20]
n_cols = 4
n_rows = int(np.ceil(len(features_to_plot) / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))
axes = axes.ravel()

for idx, col in enumerate(features_to_plot):
    axes[idx].hist(df[col].dropna(), bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    axes[idx].set_title(col, fontsize=10, fontweight='bold')
    axes[idx].set_xlabel('Value')
    axes[idx].set_ylabel('Frequency')
    axes[idx].grid(axis='y', alpha=0.3)

for idx in range(len(features_to_plot), len(axes)):
    axes[idx].axis('off')

plt.suptitle('Distribution of Numerical Features', fontsize=16, fontweight='bold', y=1.001)
plt.tight_layout()
plt.savefig('reports/feature_distributions.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/feature_distributions.png")

# Visualization 4: URL Length analysis (if exists)
url_length_col = None
for col in df.columns:
    if col.lower() == 'urllength':
        url_length_col = col
        break

if url_length_col:
    print("   • URL length analysis...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    for label in df[target_column].unique():
        class_name = 'Legitimate' if label == 0 else 'Phishing'
        data = df[df[target_column] == label][url_length_col]
        axes[0].hist(data, bins=50, alpha=0.6, label=class_name, edgecolor='black')
    
    axes[0].set_xlabel('URL Length', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('URL Length Distribution by Class', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    df_plot = df.copy()
    df_plot['Class'] = df_plot[target_column].map({0: 'Legitimate', 1: 'Phishing'})
    sns.boxplot(x='Class', y=url_length_col, data=df_plot, ax=axes[1], palette=['#2ecc71', '#e74c3c'])
    axes[1].set_title('URL Length Comparison', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('URL Length', fontsize=12)
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('reports/url_length_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Saved: reports/url_length_analysis.png")

# Visualization 5: Phishing vs Legitimate comparison
print("   • Phishing vs Legitimate comparison...")
top_features = target_corr.head(9).index.tolist()
top_features = [f for f in top_features if f != target_column][:8]

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.ravel()

for idx, feature in enumerate(top_features):
    for label in [0, 1]:
        class_name = 'Legitimate' if label == 0 else 'Phishing'
        color = '#2ecc71' if label == 0 else '#e74c3c'
        data = df[df[target_column] == label][feature]
        axes[idx].hist(data, bins=30, alpha=0.6, label=class_name, color=color, edgecolor='black')
    
    axes[idx].set_title(feature, fontsize=11, fontweight='bold')
    axes[idx].set_xlabel('Value')
    axes[idx].set_ylabel('Frequency')
    axes[idx].legend()
    axes[idx].grid(axis='y', alpha=0.3)

plt.suptitle('Feature Comparison: Phishing vs Legitimate URLs', fontsize=16, fontweight='bold', y=1.001)
plt.tight_layout()
plt.savefig('reports/phishing_vs_legitimate_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/phishing_vs_legitimate_comparison.png")

# Visualization 6: Outlier analysis
print("   • Outlier analysis...")
features_for_outliers = numerical_cols[:16]

fig, axes = plt.subplots(4, 4, figsize=(20, 16))
axes = axes.ravel()

for idx, col in enumerate(features_for_outliers):
    axes[idx].boxplot(df[col].dropna(), vert=True, patch_artist=True,
                      boxprops=dict(facecolor='lightblue', alpha=0.7),
                      medianprops=dict(color='red', linewidth=2))
    axes[idx].set_title(col, fontsize=10, fontweight='bold')
    axes[idx].set_ylabel('Value')
    axes[idx].grid(axis='y', alpha=0.3)

plt.suptitle('Outlier Detection - Box Plots', fontsize=16, fontweight='bold', y=1.001)
plt.tight_layout()
plt.savefig('reports/outlier_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/outlier_analysis.png")

# Data leakage analysis
print("\n[9/10] Analyzing potential data leakage...")
url_only_keywords = ['url', 'domain', 'tld', 'length', 'char', 'digit', 
                      'letter', 'special', 'https', 'ip', 'subdomain', 'obfuscation']
webpage_keywords = ['title', 'code', 'popup', 'iframe', 'form', 'social',
                     'button', 'field', 'image', 'css', 'js', 'redirect',
                     'favicon', 'robots', 'responsive', 'description', 'copyright']

url_only_features = []
webpage_derived_features = []

for col in numerical_cols:
    col_lower = col.lower()
    if any(keyword in col_lower for keyword in url_only_keywords):
        url_only_features.append(col)
    elif any(keyword in col_lower for keyword in webpage_keywords):
        webpage_derived_features.append(col)

print(f"✓ URL-only features: {len(url_only_features)}")
print(f"✓ Webpage-derived features: {len(webpage_derived_features)}")

leakage_threshold = 0.95
potential_leakage = target_corr[target_corr > leakage_threshold]
potential_leakage = potential_leakage[potential_leakage.index != target_column]

if len(potential_leakage) > 0:
    print(f"⚠ WARNING: {len(potential_leakage)} features with correlation > {leakage_threshold}")
else:
    print(f"✓ No obvious data leakage (correlation > {leakage_threshold})")

# Generate comprehensive report
print("\n[10/10] Generating comprehensive report...")

report = []
report.append("=" * 80)
report.append("PhishGuard AI - Exploratory Data Analysis Report")
report.append("PhiUSIIL Phishing URL Dataset")
report.append("=" * 80)
report.append("")

report.append("1. DATASET OVERVIEW")
report.append("-" * 80)
report.append(f"Dataset Path: data/PhiUSIIL_Phishing_URL_Dataset.csv")
report.append(f"Total Samples: {df.shape[0]:,}")
report.append(f"Total Features: {df.shape[1]:,}")
report.append(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
report.append("")

report.append("2. TARGET VARIABLE")
report.append("-" * 80)
report.append(f"Target Column: {target_column}")
report.append(f"Classes: {df[target_column].nunique()}")
report.append("")
report.append("Class Distribution:")
for idx, row in class_df.iterrows():
    report.append(f"  {row['Label']:15s} ({row['Class']}): {row['Count']:7,} ({row['Percentage']:5.2f}%)")
if len(class_dist) == 2:
    report.append(f"\nImbalance Ratio: {imbalance_ratio:.2f}:1")
report.append("")

report.append("3. DATA QUALITY")
report.append("-" * 80)
report.append(f"Total Missing Values: {df.isnull().sum().sum():,}")
report.append(f"Missing Data Percentage: {(df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100):.2f}%")
report.append(f"Duplicate Rows: {duplicate_count:,}")
report.append(f"Duplicate Percentage: {duplicate_percentage:.2f}%")
report.append("")

report.append("4. FEATURE TYPES")
report.append("-" * 80)
report.append(f"Numerical Features: {len(numerical_cols)}")
report.append(f"Categorical Features: {len(categorical_cols)}")
report.append(f"Total Features (excluding target): {len(numerical_cols) + len(categorical_cols)}")
report.append("")

report.append("5. TOP FEATURES CORRELATED WITH TARGET")
report.append("-" * 80)
top_10_corr = target_corr.head(11)
for idx, (feat, corr_val) in enumerate(top_10_corr.items(), 1):
    if feat != target_column:
        report.append(f"{idx:2d}. {feat:40s}: {corr_val:.4f}")
report.append("")

report.append("6. DATA LEAKAGE ANALYSIS")
report.append("-" * 80)
report.append(f"URL-Only Features: {len(url_only_features)}")
report.append(f"Webpage-Derived Features: {len(webpage_derived_features)}")
report.append("")
if len(potential_leakage) > 0:
    report.append(f"⚠ WARNING: {len(potential_leakage)} features with correlation > {leakage_threshold}")
    for feat, corr_val in potential_leakage.items():
        report.append(f"  • {feat}: {corr_val:.4f}")
else:
    report.append(f"✓ No obvious data leakage detected (threshold: {leakage_threshold})")
report.append("")

report.append("7. KEY FINDINGS")
report.append("-" * 80)

findings = []
if len(class_dist) == 2 and imbalance_ratio > 1.5:
    findings.append(f"• Dataset is IMBALANCED (ratio: {imbalance_ratio:.2f}:1)")
    findings.append("  Recommendation: Use SMOTE, class weights, or stratified sampling")
elif len(class_dist) == 2:
    findings.append(f"• Dataset is relatively BALANCED (ratio: {imbalance_ratio:.2f}:1)")

if df.isnull().sum().sum() == 0:
    findings.append("• No missing values detected - dataset is complete")
else:
    findings.append(f"• {df.isnull().sum().sum():,} missing values found")

if duplicate_count > 0:
    findings.append(f"• {duplicate_count:,} duplicate rows detected")
    findings.append("  Recommendation: Remove duplicates during preprocessing")

if len(webpage_derived_features) > 0:
    findings.append(f"• {len(webpage_derived_features)} webpage-derived features detected")
    findings.append("  ⚠ These may not be available for real-time detection")

for finding in findings:
    report.append(finding)

report.append("")
report.append("8. RECOMMENDATIONS FOR NEXT STEPS")
report.append("-" * 80)
report.append("• Proceed with feature engineering and selection")
report.append("• Consider creating URL-only feature subset")
report.append("• Apply preprocessing (scaling, encoding)")
report.append("• Use stratified train-test split")
if len(class_dist) == 2 and imbalance_ratio > 1.5:
    report.append("• Address class imbalance (SMOTE or class weights)")
report.append("• Train and evaluate multiple ML algorithms")
report.append("• Implement explainability (SHAP/LIME)")
report.append("")
report.append("=" * 80)
report.append("End of Report")
report.append("=" * 80)

report_text = "\n".join(report)
with open('reports/eda_report.txt', 'w', encoding='utf-8') as f:
    f.write(report_text)

print("✓ Saved: reports/eda_report.txt")

print("\n" + "=" * 80)
print("EXPLORATORY DATA ANALYSIS COMPLETE!")
print("=" * 80)
print(f"\nFiles Created:")
print("  1. reports/eda_report.txt")
print("  2. reports/missing_values.csv")
print("  3. reports/class_distribution.csv")
print("  4. reports/feature_summary.csv")
print("  5. reports/class_distribution.png")
print("  6. reports/correlation_heatmap_top.png")
print("  7. reports/feature_distributions.png")
if url_length_col:
    print("  8. reports/url_length_analysis.png")
print(f"  {9 if url_length_col else 8}. reports/phishing_vs_legitimate_comparison.png")
print(f"  {10 if url_length_col else 9}. reports/outlier_analysis.png")

print(f"\nDataset: {df.shape[0]:,} rows × {df.shape[1]:,} columns")
print(f"Target: {target_column}")
print(f"Classes: {len(class_dist)}")
print(f"Missing Values: {df.isnull().sum().sum():,}")
print(f"Duplicates: {duplicate_count:,}")

print("\n✓ All EDA tasks completed successfully!")
print("\n⚠ STOP - Waiting for approval before proceeding to preprocessing and model training.")
