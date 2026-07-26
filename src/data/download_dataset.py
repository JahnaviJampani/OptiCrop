"""
download_dataset.py
-------------------
Downloads the Crop Recommendation dataset from a public source and saves it
to data/raw/crop_recommendation.csv.

Dataset source:
    Originally published on Kaggle by Atharva Ingle:
    https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

    This script fetches the same data from a publicly mirrored GitHub source
    so no Kaggle account or API key is required.

Run:
    python src/data/download_dataset.py
"""

import os
import sys
import urllib.request

import pandas as pd

# ---------------------------------------------------------------------------
# Resolve project root regardless of where the script is called from
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from config import RAW_DATA_DIR, FEATURE_COLUMNS, TARGET_COLUMN

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATASET_URL = (
    "https://raw.githubusercontent.com/atharvaingle/Crop-Recommendation-Dataset/master/"
    "Crop%20Recommendation%20Dataset/Crop_recommendation.csv"
)
SAVE_PATH = os.path.join(RAW_DATA_DIR, "crop_recommendation.csv")
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def download_dataset(url: str, save_path: str) -> None:
    """Download the CSV file from *url* and save it to *save_path*.

    Args:
        url:       Public URL of the raw CSV file.
        save_path: Local file path where the CSV will be saved.

    Raises:
        urllib.error.URLError: If the network request fails.
        OSError:               If the file cannot be written to disk.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS URL: {url}")

    print(f"Downloading dataset from:\n  {url}\n")
    with urllib.request.urlopen(url) as response:  # nosec B310 — scheme validated above
        data = response.read()
    with open(save_path, "wb") as f:
        f.write(data)
    print(f"Dataset saved to:\n  {save_path}\n")


def load_dataset(path: str) -> pd.DataFrame:
    """Load the CSV at *path* into a DataFrame.

    Args:
        path: Path to the CSV file.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist at *path*.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    return df


def validate_columns(df: pd.DataFrame, required: list) -> None:
    """Check that all *required* columns are present in *df*.

    Args:
        df:       DataFrame to validate.
        required: List of column names that must exist.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print("Column validation passed. All required columns are present.\n")


def print_summary(df: pd.DataFrame) -> None:
    """Print a basic summary of the dataset.

    Args:
        df: DataFrame to summarise.
    """
    print("=" * 45)
    print("           DATASET SUMMARY")
    print("=" * 45)

    print(f"Shape            : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns          : {list(df.columns)}")
    print(f"Missing values   : {df.isnull().sum().sum()}")
    print(f"Duplicate rows   : {df.duplicated().sum()}")
    print(f"Unique crops     : {df[TARGET_COLUMN].nunique()}")
    print(f"Crop labels      : {sorted(df[TARGET_COLUMN].unique())}")

    print("=" * 45)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """Orchestrate download, validation, and summary of the dataset."""
    try:
        download_dataset(DATASET_URL, SAVE_PATH)
        df = load_dataset(SAVE_PATH)
        validate_columns(df, REQUIRED_COLUMNS)
        print_summary(df)

    except FileNotFoundError as e:
        print(f"[ERROR] File not found: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"[ERROR] Validation failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
