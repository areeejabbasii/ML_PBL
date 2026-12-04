"""
PhishGuard AI - Visualization Generator for Preprocessed Data
Creates visualizations for extracted URL features.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_datasets():
    """Load train, validation, and test datasets."""
    print("Loading datasets...")
    
    train = pd.read_csv('data/train.csv')
    val = pd.read_csv('data/validation.csv')
    test = pd.read_csv('data/test.csv')
    
    print(f"  Train: {train.shape}")
    print(f"  Validation: {val.shape}")
    print(f"  Test: {test.shape}")
    
    return train, val, test


def plot_class_distribution(train, val, test):
    """Plot class distribution across splits."""
    print("\n1. Creating class distribution visualization...")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    datasets = [
        (train, 'Training Set', axes[0]),
        (val, 'Validation Set', axes[1]),
        (test, 'Test Set', axes[2])
    ]
    
    colors = ['#2ecc71', '#e74c3c']
    labels = ['Legitimate', 'Phishing']
    
    for data, title, ax in datasets:
        counts = data['label'].value_counts().sort_index()
        ax.bar(labels, counts.values, color=colors, alpha=0.8, edgecolor='black')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel('Count')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(counts.values):
            ax.text(i, v + 500, f'{v:,}\n({v/len(data)*100:.1f}%)',
                   ha='center', fontweight='bold', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('reports/figures/class_distribution_splits.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("   [OK] Saved: reports/figures/class_distribution_splits.png")


def plot_feature_distributions(train):
    """Plot distributions of extracted features."""
    print("\n2. Creating feature distribution plots...")
    
    # Remove label column
    features = [col for col in train.columns if col != 'label']
    
    # Select first 20 features
    features_to_plot = features[:20]
    
    n_cols = 4
    n_rows = int(np.ceil(len(features_to_plot) / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))
    axes = axes.ravel()
    
    for idx, feature in enumerate(features_to_plot):
        axes[idx].hist(train[feature], bins=50, color='steelblue',
                      alpha=0.7, edgecolor='black')
        axes[idx].set_title(feature, fontsize=10, fontweight='bold')
        axes[idx].set_xlabel('Value')
        axes[idx].set_ylabel('Frequency')
        axes[idx].grid(axis='y', alpha=0.3)
    
    # Hide extra subplots
    for idx in range(len(features_to_plot), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('URL Feature Distributions (Training Set)', fontsize=16,
                fontweight='bold', y=1.001)
    plt.tight_layout()
    plt.savefig('reports/figures/feature_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("   [OK] Saved: reports/figures/feature_distributions.png")


def plot_correlation_heatmap(train):
    """Plot correlation heatmap of features."""
    print("\n3. Creating correlation heatmap...")
    
    # Calculate correlation matrix
    corr_matrix = train.corr()
    
    # Plot full heatmap (smaller annotations)
    plt.figure(figsize=(20, 18))
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0,
                linewidths=0.5, cbar_kws={'label': 'Correlation'})
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('reports/figures/correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Top correlations with target
    target_corr = corr_matrix['label'].abs().sort_values(ascending=False)
    top_features = target_corr.head(21).index.tolist()  # Include label
    
    # Plot top correlations
    top_corr_matrix = train[top_features].corr()
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(top_corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                linewidths=1, cbar_kws={'label': 'Correlation'})
    plt.title('Top 20 Features - Correlation with Target', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('reports/figures/correlation_heatmap_top20.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("   [OK] Saved: reports/figures/correlation_heatmap.png")
    print("   [OK] Saved: reports/figures/correlation_heatmap_top20.png")
    
    return target_corr


def plot_feature_comparison(train, target_corr):
    """Plot feature comparison between phishing and legitimate URLs."""
    print("\n4. Creating phishing vs legitimate comparison...")
    
    # Select top 8 features (excluding label)
    top_features = [f for f in target_corr.head(9).index if f != 'label'][:8]
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.ravel()
    
    for idx, feature in enumerate(top_features):
        for label in [0, 1]:
            class_name = 'Legitimate' if label == 0 else 'Phishing'
            color = '#2ecc71' if label == 0 else '#e74c3c'
            data = train[train['label'] == label][feature]
            
            axes[idx].hist(data, bins=30, alpha=0.6, label=class_name,
                          color=color, edgecolor='black')
        
        axes[idx].set_title(feature, fontsize=11, fontweight='bold')
        axes[idx].set_xlabel('Value')
        axes[idx].set_ylabel('Frequency')
        axes[idx].legend()
        axes[idx].grid(axis='y', alpha=0.3)
    
    plt.suptitle('Feature Comparison: Phishing vs Legitimate URLs',
                fontsize=16, fontweight='bold', y=1.001)
    plt.tight_layout()
    plt.savefig('reports/figures/phishing_vs_legitimate.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("   [OK] Saved: reports/figures/phishing_vs_legitimate.png")


def plot_feature_importance_by_correlation(target_corr):
    """Plot feature importance based on correlation with target."""
    print("\n5. Creating feature importance plot...")
    
    # Get top 15 features (excluding label)
    top_15 = target_corr[target_corr.index != 'label'].head(15)
    
    plt.figure(figsize=(12, 8))
    colors = ['#e74c3c' if corr > 0.3 else '#3498db' for corr in top_15.values]
    bars = plt.barh(range(len(top_15)), top_15.values, color=colors, alpha=0.8, edgecolor='black')
    plt.yticks(range(len(top_15)), top_15.index)
    plt.xlabel('Absolute Correlation with Target', fontsize=12, fontweight='bold')
    plt.title('Top 15 Features by Correlation with Phishing Label',
             fontsize=14, fontweight='bold', pad=20)
    plt.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(top_15.values):
        plt.text(v + 0.01, i, f'{v:.3f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('reports/figures/feature_importance_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("   [OK] Saved: reports/figures/feature_importance_correlation.png")


def plot_boxplots(train):
    """Create box plots for top features."""
    print("\n6. Creating box plots for top features...")
    
    # Get features with highest variance
    variances = train.drop('label', axis=1).var().sort_values(ascending=False)
    top_features = variances.head(16).index.tolist()
    
    fig, axes = plt.subplots(4, 4, figsize=(20, 16))
    axes = axes.ravel()
    
    train_copy = train.copy()
    train_copy['Class'] = train_copy['label'].map({0: 'Legitimate', 1: 'Phishing'})
    
    for idx, feature in enumerate(top_features):
        sns.boxplot(x='Class', y=feature, data=train_copy, ax=axes[idx],
                   palette=['#2ecc71', '#e74c3c'])
        axes[idx].set_title(feature, fontsize=10, fontweight='bold')
        axes[idx].grid(axis='y', alpha=0.3)
    
    plt.suptitle('Feature Box Plots by Class', fontsize=16, fontweight='bold', y=1.001)
    plt.tight_layout()
    plt.savefig('reports/figures/feature_boxplots.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("   [OK] Saved: reports/figures/feature_boxplots.png")


def main():
    """Generate all visualizations."""
    print("=" * 80)
    print("PhishGuard AI - Visualization Generator")
    print("=" * 80)
    
    # Create figures directory
    Path('reports/figures').mkdir(parents=True, exist_ok=True)
    
    # Load datasets
    train, val, test = load_datasets()
    
    # Generate visualizations
    plot_class_distribution(train, val, test)
    plot_feature_distributions(train)
    target_corr = plot_correlation_heatmap(train)
    plot_feature_comparison(train, target_corr)
    plot_feature_importance_by_correlation(target_corr)
    plot_boxplots(train)
    
    print("\n" + "=" * 80)
    print("All visualizations generated successfully!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  1. class_distribution_splits.png")
    print("  2. feature_distributions.png")
    print("  3. correlation_heatmap.png")
    print("  4. correlation_heatmap_top20.png")
    print("  5. phishing_vs_legitimate.png")
    print("  6. feature_importance_correlation.png")
    print("  7. feature_boxplots.png")
    print("\nLocation: reports/figures/")
    print("=" * 80)


if __name__ == "__main__":
    main()
