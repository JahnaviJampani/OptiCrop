"""
preprocess_data.py
------------------
Prepares the OptiCrop crop recommendation dataset for machine learning.

Steps:
    1. Load raw CSV
    2. Validate columns
    3. Separate features (X) and target (y)
    4. Split into train / test sets  (80 / 20, stratified)
    5. Fit StandardScaler on X_train only, then transform both splits
    6. Save unscaled splits  →  data/processed/
    7. Save fitted scaler    →  models/scaler.pkl
    8. Save label encoder    →  models/label_encoder.pkl

Run:
    python src/preprocessing/preprocess_data.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Resolve project root so config is importable from any working directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    FEATURE_COLUMNS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    TARGET_COLUMN,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATASET_PATH  = RAW_DATA_DIR / "crop_recommendation.csv"
SCALER_PATH   = MODELS_DIR   / "scaler.pkl"
ENCODER_PATH  = MODELS_DIR   / "label_encoder.pkl"
TEST_SIZE     = 0.20
RANDOM_STATE  = 42


# ---------------------------------------------------------------------------
# Step 1 — Load
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> pd.DataFrame:
    """Load the raw crop recommendation CSV into a DataFrame.

    Args:
        path: Absolute path to the CSV file.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the CSV does not exist at *path*.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Run  python src/data/download_dataset.py  first."
        )
    df = pd.read_csv(path)
    return df


# ---------------------------------------------------------------------------
# Step 2 — Validate
# ---------------------------------------------------------------------------

def validate_columns(df: pd.DataFrame) -> None:
    """Confirm every required feature and target column is present.

    Args:
        df: The loaded DataFrame.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing  = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


# ---------------------------------------------------------------------------
# Step 3 — Separate X and y
# ---------------------------------------------------------------------------

def split_features_target(df: pd.DataFrame):
    """Separate the DataFrame into feature matrix X and target series y.

    Args:
        df: The validated crop recommendation DataFrame.

    Returns:
        Tuple (X, y) where X is a DataFrame of features and y is a Series.
    """
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


# ---------------------------------------------------------------------------
# Step 4 — Train / test split
# ---------------------------------------------------------------------------

def split_train_test(X: pd.DataFrame, y: pd.Series):
    """Split X and y into stratified train and test sets.

    Uses test_size=0.20 and random_state=42 so results are reproducible.
    Stratification preserves the class distribution in both splits.

    Args:
        X: Feature DataFrame.
        y: Target Series.

    Returns:
        Tuple (X_train, X_test, y_train, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Step 5 — Scale features
# ---------------------------------------------------------------------------

def fit_and_scale(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Fit StandardScaler on X_train, then transform both splits.

    The scaler is fitted exclusively on training data to prevent
    data leakage from the test set.

    Args:
        X_train: Training feature DataFrame.
        X_test:  Test feature DataFrame.

    Returns:
        Tuple (X_train_scaled, X_test_scaled, fitted_scaler) where the
        scaled arrays are DataFrames with the original column names.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)

    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train),
        columns=FEATURE_COLUMNS,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=FEATURE_COLUMNS,
        index=X_test.index,
    )
    return X_train_scaled, X_test_scaled, scaler


# ---------------------------------------------------------------------------
# Step 6 — Encode labels
# ---------------------------------------------------------------------------

def encode_labels(y_train: pd.Series, y_test: pd.Series):
    """Fit a LabelEncoder on y_train and transform both splits.

    Encoding is fitted on training labels only.

    Args:
        y_train: Training target Series (string crop names).
        y_test:  Test target Series (string crop names).

    Returns:
        Tuple (y_train_enc, y_test_enc, fitted_encoder) where encoded
        values are integer arrays and the encoder stores the class mapping.
    """
    encoder = LabelEncoder()
    encoder.fit(y_train)

    y_train_enc = pd.Series(
        encoder.transform(y_train),
        index=y_train.index,
        name=TARGET_COLUMN,
    )
    y_test_enc = pd.Series(
        encoder.transform(y_test),
        index=y_test.index,
        name=TARGET_COLUMN,
    )
    return y_train_enc, y_test_enc, encoder


# ---------------------------------------------------------------------------
# Step 7 — Save processed data
# ---------------------------------------------------------------------------

def save_splits(
    X_train: pd.DataFrame,
    X_test:  pd.DataFrame,
    y_train: pd.Series,
    y_test:  pd.Series,
    out_dir: Path,
) -> None:
    """Save the four unscaled train/test splits as CSV files.

    Args:
        X_train: Training features.
        X_test:  Test features.
        y_train: Training labels (encoded integers).
        y_test:  Test labels (encoded integers).
        out_dir: Directory where CSVs will be written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(out_dir / "X_train.csv", index=False)
    X_test.to_csv( out_dir / "X_test.csv",  index=False)
    y_train.to_csv(out_dir / "y_train.csv", index=False, header=True)
    y_test.to_csv( out_dir / "y_test.csv",  index=False, header=True)


def save_artifacts(scaler: StandardScaler, encoder: LabelEncoder, models_dir: Path) -> None:
    """Serialise the fitted scaler and label encoder with joblib.

    Args:
        scaler:     Fitted StandardScaler instance.
        encoder:    Fitted LabelEncoder instance.
        models_dir: Directory where .pkl files will be written.
    """
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(scaler,  models_dir / "scaler.pkl")
    joblib.dump(encoder, models_dir / "label_encoder.pkl")


# ---------------------------------------------------------------------------
# Step 8 — Print summary
# ---------------------------------------------------------------------------

def print_summary(
    df:       pd.DataFrame,
    X_train:  pd.DataFrame,
    X_test:   pd.DataFrame,
    y_train:  pd.Series,
    y_test:   pd.Series,
    encoder:  LabelEncoder,
) -> None:
    """Print a structured summary of all preprocessing outputs.

    Args:
        df:      Original full DataFrame.
        X_train: Training feature split.
        X_test:  Test feature split.
        y_train: Training label split.
        y_test:  Test label split.
        encoder: Fitted LabelEncoder (used to list class names).
    """
    sep = "=" * 50

    print(f"\n{sep}")
    print("  PREPROCESSING SUMMARY")
    print(sep)
    print(f"  Original dataset shape : {df.shape}")
    print(f"  Training set shape     : {X_train.shape}")
    print(f"  Test set shape         : {X_test.shape}")
    print(f"  Number of classes      : {len(encoder.classes_)}")
    print(f"  Class names            : {list(encoder.classes_)}")

    print(f"\n{sep}")
    print("  SAVED FILES")
    print(sep)

    saved = {
        "data/processed/X_train.csv": X_train.shape,
        "data/processed/X_test.csv":  X_test.shape,
        "data/processed/y_train.csv": y_train.shape,
        "data/processed/y_test.csv":  y_test.shape,
        "models/scaler.pkl":          "(fitted StandardScaler)",
        "models/label_encoder.pkl":   "(fitted LabelEncoder)",
    }
    for name, info in saved.items():
        print(f"  {name:<35} {info}")

    print(f"{sep}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """Run the full preprocessing pipeline."""
    try:
        # Load & validate
        df = load_dataset(DATASET_PATH)
        validate_columns(df)

        # Separate X / y
        X, y = split_features_target(df)

        # Train / test split (unscaled)
        X_train, X_test, y_train, y_test = split_train_test(X, y)

        # Scale features (fit on train only)
        X_train_scaled, X_test_scaled, scaler = fit_and_scale(X_train, X_test)

        # Encode labels (fit on train only)
        y_train_enc, y_test_enc, encoder = encode_labels(y_train, y_test)

        # Save unscaled splits and encoded labels
        save_splits(X_train, X_test, y_train_enc, y_test_enc, PROCESSED_DATA_DIR)

        # Save fitted artifacts
        save_artifacts(scaler, encoder, MODELS_DIR)

        # Print summary
        print_summary(df, X_train, X_test, y_train_enc, y_test_enc, encoder)

    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"\n[ERROR] Validation failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
