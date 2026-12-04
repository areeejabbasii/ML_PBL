"""
PhishGuard AI - Data Preprocessing Module

Applies URL feature extraction to the dataset and prepares data for ML training.

Steps:
1. Load original dataset
2. Extract URL-only features
3. Validate and clean data
4. Split into train/validation/test
5. Apply feature scaling
6. Save processed datasets

Author: PhishGuard AI Team
Date: 2024
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import feature extraction
from feature_extraction import extract_url_features, get_feature_names


def load_original_dataset(filepath: str) -> pd.DataFrame:
    """
    Load the original PhiUSIIL dataset.
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        DataFrame with original data
    """
    print(f"Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"âœ“ Loaded {len(df):,} samples with {len(df.columns)} columns")
    return df


def extract_features_from_dataset(df: pd.DataFrame, url_column: str = 'URL') -> pd.DataFrame:
    """
    Extract URL-only features from the dataset.
    
    Args:
        df: Original dataset
        url_column: Name of URL column
        
    Returns:
        DataFrame with extracted features
    """
    print(f"\nExtracting features from '{url_column}' column...")
    print(f"Total URLs to process: {len(df):,}")
    
    # Extract features for each URL with progress bar
    features_list = []
    for idx, url in enumerate(tqdm(df[url_column], desc="Extracting features")):
        features = extract_url_features(url)
        features_list.append(features)
    
    # Convert to DataFrame
    features_df = pd.DataFrame(features_list)
    
    print(f"âœ“ Extracted {len(features_df.columns)} features from {len(features_df):,} URLs")
    
    return features_df


def validate_extracted_features(features_df: pd.DataFrame) -> dict:
    """
    Validate extracted features.
    
    Args:
        features_df: DataFrame with extracted features
        
    Returns:
        Dictionary with validation results
    """
    print("\nValidating extracted features...")
    
    results = {
        'total_samples': len(features_df),
        'total_features': len(features_df.columns),
        'missing_values': features_df.isnull().sum().sum(),
        'duplicate_rows': features_df.duplicated().sum(),
        'constant_features': [],
        'features_with_inf': []
    }
    
    # Check for constant features
    for col in features_df.columns:
        if features_df[col].nunique() == 1:
            results['constant_features'].append(col)
    
    # Check for infinite values
    for col in features_df.select_dtypes(include=[np.number]).columns:
        if np.isinf(features_df[col]).any():
            results['features_with_inf'].append(col)
    
    # Print results
    print(f"  Total samples: {results['total_samples']:,}")
    print(f"  Total features: {results['total_features']}")
    print(f"  Missing values: {results['missing_values']}")
    print(f"  Duplicate rows: {results['duplicate_rows']}")
    print(f"  Constant features: {len(results['constant_features'])}")
    print(f"  Features with inf: {len(results['features_with_inf'])}")
    
    if results['missing_values'] == 0 and len(results['features_with_inf']) == 0:
        print("âœ“ All validation checks passed")
    else:
        print("âš  Some validation issues detected")
    
    return results


def split_dataset(features_df: pd.DataFrame, 
                  labels: pd.Series,
                  test_size: float = 0.15,
                  val_size: float = 0.15,
                  random_state: int = 42) -> tuple:
    """
    Split dataset into train, validation, and test sets with stratification.
    
    Args:
        features_df: Feature DataFrame
        labels: Target labels
        test_size: Proportion for test set
        val_size: Proportion for validation set
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    print(f"\nSplitting dataset...")
    print(f"  Test size: {test_size * 100}%")
    print(f"  Validation size: {val_size * 100}%")
    print(f"  Train size: {(1 - test_size - val_size) * 100}%")
    print(f"  Random state: {random_state}")
    
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        features_df, 
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )
    
    # Second split: separate validation from train
    # Adjust val_size relative to remaining data
    val_size_adjusted = val_size / (1 - test_size)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=y_temp
    )
    
    print(f"\nâœ“ Dataset split complete:")
    print(f"  Training: {len(X_train):,} samples ({len(X_train)/len(features_df)*100:.1f}%)")
    print(f"  Validation: {len(X_val):,} samples ({len(X_val)/len(features_df)*100:.1f}%)")
    print(f"  Test: {len(X_test):,} samples ({len(X_test)/len(features_df)*100:.1f}%)")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def print_class_distribution(y_train, y_val, y_test, labels_all):
    """
    Print class distribution for each split.
    
    Args:
        y_train: Training labels
        y_val: Validation labels
        y_test: Test labels
        labels_all: All labels (original)
    """
    print("\nClass Distribution:")
    print("=" * 70)
    
    # Original distribution
    dist_all = labels_all.value_counts(normalize=True).sort_index() * 100
    print(f"Original Dataset:")
    for cls, pct in dist_all.items():
        label_name = "Legitimate" if cls == 0 else "Phishing"
        print(f"  Class {cls} ({label_name}): {pct:.2f}%")
    
    # Training distribution
    dist_train = y_train.value_counts(normalize=True).sort_index() * 100
    print(f"\nTraining Set ({len(y_train):,} samples):")
    for cls, pct in dist_train.items():
        label_name = "Legitimate" if cls == 0 else "Phishing"
        print(f"  Class {cls} ({label_name}): {pct:.2f}%")
    
    # Validation distribution
    dist_val = y_val.value_counts(normalize=True).sort_index() * 100
    print(f"\nValidation Set ({len(y_val):,} samples):")
    for cls, pct in dist_val.items():
        label_name = "Legitimate" if cls == 0 else "Phishing"
        print(f"  Class {cls} ({label_name}): {pct:.2f}%")
    
    # Test distribution
    dist_test = y_test.value_counts(normalize=True).sort_index() * 100
    print(f"\nTest Set ({len(y_test):,} samples):")
    for cls, pct in dist_test.items():
        label_name = "Legitimate" if cls == 0 else "Phishing"
        print(f"  Class {cls} ({label_name}): {pct:.2f}%")


def apply_feature_scaling(X_train, X_val, X_test, scaler_path: str = None):
    """
    Apply StandardScaler to features.
    Fit on training data only to avoid data leakage.
    
    Args:
        X_train: Training features
        X_val: Validation features
        X_test: Test features
        scaler_path: Path to save fitted scaler
        
    Returns:
        Tuple of (X_train_scaled, X_val_scaled, X_test_scaled, scaler)
    """
    print("\nApplying feature scaling...")
    print("  Scaler: StandardScaler")
    print("  âš  Fitting on training data only (avoiding data leakage)")
    
    # Initialize scaler
    scaler = StandardScaler()
    
    # Fit on training data only
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Transform validation and test using fitted scaler
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_val_scaled = pd.DataFrame(X_val_scaled, columns=X_val.columns, index=X_val.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    
    print(f"âœ“ Feature scaling complete")
    
    # Save scaler
    if scaler_path:
        joblib.dump(scaler, scaler_path)
        print(f"âœ“ Scaler saved to: {scaler_path}")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def save_processed_datasets(X_train, X_val, X_test, y_train, y_val, y_test, output_dir: str):
    """
    Save processed datasets to CSV files.
    
    Args:
        X_train, X_val, X_test: Feature DataFrames
        y_train, y_val, y_test: Label Series
        output_dir: Directory to save files
    """
    print(f"\nSaving processed datasets to: {output_dir}")
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Combine features and labels
    train_df = X_train.copy()
    train_df['label'] = y_train.values
    
    val_df = X_val.copy()
    val_df['label'] = y_val.values
    
    test_df = X_test.copy()
    test_df['label'] = y_test.values
    
    # Save to CSV
    train_path = f"{output_dir}/train.csv"
    val_path = f"{output_dir}/validation.csv"
    test_path = f"{output_dir}/test.csv"
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"âœ“ Training set saved: {train_path}")
    print(f"  Shape: {train_df.shape}")
    
    print(f"âœ“ Validation set saved: {val_path}")
    print(f"  Shape: {val_df.shape}")
    
    print(f"âœ“ Test set saved: {test_path}")
    print(f"  Shape: {test_df.shape}")


def main():
    """
    Main preprocessing pipeline.
    """
    print("=" * 80)
    print("PhishGuard AI - Data Preprocessing Pipeline")
    print("=" * 80)
    
    # Paths
    dataset_path = "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    output_dir = "data"
    models_dir = "models"
    
    # Create directories
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load original dataset
    print("\n[STEP 1/7] Loading Original Dataset")
    print("-" * 80)
    df_original = load_original_dataset(dataset_path)
    
    # Verify URL column exists
    if 'URL' not in df_original.columns:
        print("âœ— ERROR: 'URL' column not found in dataset")
        print("Available columns:", df_original.columns.tolist()[:10])
        return
    
    # Verify target column exists
    if 'label' not in df_original.columns:
        print("âœ— ERROR: 'label' column not found in dataset")
        return
    
    print(f"âœ“ Dataset loaded successfully")
    print(f"âœ“ URL column found: 'URL'")
    print(f"âœ“ Target column found: 'label'")
    
    # Step 2: Extract URL features
    print("\n[STEP 2/7] Extracting URL-Only Features")
    print("-" * 80)
    features_df = extract_features_from_dataset(df_original, url_column='URL')
    
    # Step 3: Validate features
    print("\n[STEP 3/7] Validating Extracted Features")
    print("-" * 80)
    validation_results = validate_extracted_features(features_df)
    
    # Step 4: Save extracted features dataset
    print("\n[STEP 4/7] Saving Extracted Features Dataset")
    print("-" * 80)
    features_with_labels = features_df.copy()
    features_with_labels['label'] = df_original['label'].values
    
    extracted_path = f"{output_dir}/url_features_dataset.csv"
    features_with_labels.to_csv(extracted_path, index=False)
    print(f"âœ“ Saved to: {extracted_path}")
    print(f"  Shape: {features_with_labels.shape}")
    
    # Step 5: Split dataset
    print("\n[STEP 5/7] Splitting Dataset")
    print("-" * 80)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        features_df,
        df_original['label'],
        test_size=0.15,
        val_size=0.15,
        random_state=42
    )
    
    # Print class distribution
    print_class_distribution(y_train, y_val, y_test, df_original['label'])
    
    # Step 6: Apply feature scaling
    print("\n[STEP 6/7] Feature Scaling")
    print("-" * 80)
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = apply_feature_scaling(
        X_train, X_val, X_test,
        scaler_path=f"{models_dir}/scaler.pkl"
    )
    
    # Step 7: Save processed datasets
    print("\n[STEP 7/7] Saving Processed Datasets")
    print("-" * 80)
    save_processed_datasets(
        X_train_scaled, X_val_scaled, X_test_scaled,
        y_train, y_val, y_test,
        output_dir
    )
    
    # Final summary
    print("\n" + "=" * 80)
    print("PREPROCESSING COMPLETE")
    print("=" * 80)
    print(f"\nâœ“ Extracted {len(features_df.columns)} URL-only features")
    print(f"âœ“ Processed {len(features_df):,} samples")
    print(f"âœ“ Training set: {len(X_train):,} samples")
    print(f"âœ“ Validation set: {len(X_val):,} samples")
    print(f"âœ“ Test set: {len(X_test):,} samples")
    print(f"\nâœ“ Files created:")
    print(f"  - {extracted_path}")
    print(f"  - {output_dir}/train.csv")
    print(f"  - {output_dir}/validation.csv")
    print(f"  - {output_dir}/test.csv")
    print(f"  - {models_dir}/scaler.pkl")
    print("\nâœ“ Ready for model training!")
    print("=" * 80)


if __name__ == "__main__":
    main()

