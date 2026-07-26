"""
analyze_dataset.py
------------------
Exploratory Data Analysis (EDA) for the OptiCrop crop recommendation dataset.

Loads data/raw/crop_recommendation.csv, prints a console summary, and saves
four visualizations to reports/figures/.

Run:
    python src/data/analyze_dataset.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Resolve project root and make config importable from any working directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import FEATURE_COLUMNS, FIGURES_DIR, RAW_DATA_DIR, TARGET_COLUMN

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATASET_PATH = RAW_DATA_DIR / "crop_recommendation.csv"

sns.set_theme(style="whitegrid", palette="Set2")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> pd.DataFrame:
    """Load the crop recommendation CSV into a DataFrame.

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
# Console summary
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame) -> None:
    """Print a structured console overview of the dataset.

    Covers shape, columns, dtypes, missing values, duplicates,
    unique crop labels, label distribution, descriptive statistics,
    and per-feature value ranges.

    Args:
        df: The loaded crop recommendation DataFrame.
    """
    sep = "=" * 50

    print(f"\n{sep}")
    print("  DATASET OVERVIEW")
    print(sep)
    print(f"  Shape            : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"  Columns          : {list(df.columns)}")

    print(f"\n{sep}")
    print("  DATA TYPES")
    print(sep)
    print(df.dtypes.to_string())

    print(f"\n{sep}")
    print("  MISSING VALUES PER COLUMN")
    print(sep)
    print(df.isnull().sum().to_string())

    print(f"\n{sep}")
    print("  DUPLICATE ROWS")
    print(sep)
    print(f"  Total duplicates : {df.duplicated().sum()}")

    print(f"\n{sep}")
    print("  CROP LABEL SUMMARY")
    print(sep)
    print(f"  Unique labels    : {df[TARGET_COLUMN].nunique()}")
    print("\n  Label distribution:")
    print(df[TARGET_COLUMN].value_counts().to_string())

    print(f"\n{sep}")
    print("  DESCRIPTIVE STATISTICS")
    print(sep)
    print(df[FEATURE_COLUMNS].describe().round(2).to_string())

    print(f"\n{sep}")
    print("  FEATURE VALUE RANGES")
    print(sep)
    for col in FEATURE_COLUMNS:
        col_min = df[col].min()
        col_max = df[col].max()
        print(f"  {col:<12} : {col_min:.2f}  —  {col_max:.2f}")

    print(f"\n{sep}\n")


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_crop_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    """Bar chart of the number of samples per crop label.

    Args:
        df:      The crop recommendation DataFrame.
        out_dir: Directory where the PNG will be saved.
    """
    counts = df[TARGET_COLUMN].value_counts()

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(x=counts.index, y=counts.values, ax=ax, hue=counts.index, palette="Set2", legend=False)
    ax.set_title("Crop Label Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Crop")
    ax.set_ylabel("Number of Samples")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()

    save_path = out_dir / "crop_distribution.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_feature_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    """Histogram with KDE for each numerical feature.

    Args:
        df:      The crop recommendation DataFrame.
        out_dir: Directory where the PNG will be saved.
    """
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, col in enumerate(FEATURE_COLUMNS):
        sns.histplot(df[col], kde=True, ax=axes[i], color="steelblue")
        axes[i].set_title(col, fontsize=11)
        axes[i].set_xlabel("")

    # Hide the unused 8th subplot (7 features, 8 cells)
    axes[len(FEATURE_COLUMNS)].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=14, fontweight="bold")
    plt.tight_layout()

    save_path = out_dir / "feature_distributions.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """Heatmap of Pearson correlations between numerical features.

    Args:
        df:      The crop recommendation DataFrame.
        out_dir: Directory where the PNG will be saved.
    """
    corr = df[FEATURE_COLUMNS].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()

    save_path = out_dir / "correlation_heatmap.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_feature_boxplots(df: pd.DataFrame, out_dir: Path) -> None:
    """Box plots showing feature value spread per crop label.

    Args:
        df:      The crop recommendation DataFrame.
        out_dir: Directory where the PNG will be saved.
    """
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for i, col in enumerate(FEATURE_COLUMNS):
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=col,
            ax=axes[i],
            hue=TARGET_COLUMN,
            palette="Set2",
            legend=False,
        )
        axes[i].set_title(col, fontsize=11)
        axes[i].set_xlabel("")
        axes[i].tick_params(axis="x", rotation=90)

    axes[len(FEATURE_COLUMNS)].set_visible(False)

    fig.suptitle("Feature Distributions by Crop Label", fontsize=14, fontweight="bold")
    plt.tight_layout()

    save_path = out_dir / "feature_boxplots.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def save_visualizations(df: pd.DataFrame, out_dir: Path) -> None:
    """Create the output directory and generate all four plots.

    Args:
        df:      The crop recommendation DataFrame.
        out_dir: Directory where all PNGs will be saved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving visualizations to: {out_dir}")

    plot_crop_distribution(df, out_dir)
    plot_feature_distributions(df, out_dir)
    plot_correlation_heatmap(df, out_dir)
    plot_feature_boxplots(df, out_dir)

    print("\nAll visualizations saved.\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """Run the full EDA pipeline: load → summarise → visualize."""
    try:
        df = load_dataset(DATASET_PATH)
        print_summary(df)
        save_visualizations(df, FIGURES_DIR)

    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error during EDA: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
