"""
train_models.py
---------------
Trains and compares five classification models for the OptiCrop crop
recommendation system, then saves the best-performing model.

Feature scaling strategy
-------------------------
Distance-based and gradient-based models (LogisticRegression, KNN, SVC)
require scaled features to perform correctly.  Tree-based models
(DecisionTree, RandomForest) are scale-invariant but are unaffected by
scaling.  To keep a single, consistent feature representation across all
models — and to ensure the saved best_model.pkl is always compatible with
the existing models/scaler.pkl — ALL models are trained on StandardScaler-
transformed features.  At inference time the app must apply scaler.pkl
before calling best_model.pkl.predict().

Input files (data/processed/):
    X_train.csv, X_test.csv, y_train.csv, y_test.csv

Output files:
    reports/generated/model_comparison.csv
    reports/generated/best_model.txt
    models/best_model.pkl

Run:
    python src/models/train_models.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------------------
# Resolve project root so config is importable from any working directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import GENERATED_DIR, MODELS_DIR, PROCESSED_DATA_DIR

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
CV_FOLDS     = 5

MODELS = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),
    "DecisionTree": DecisionTreeClassifier(
        random_state=RANDOM_STATE,
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
    ),
    "KNN": KNeighborsClassifier(),
    "SVC": SVC(
        random_state=RANDOM_STATE,
    ),
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_splits(data_dir: Path, models_dir: Path):
    """Load the processed train/test splits and apply the fitted scaler.

    Unscaled X splits are loaded from CSV, then transformed with the
    scaler that was fitted during preprocessing.  y splits are loaded
    as flat integer arrays.

    Args:
        data_dir:   Path to data/processed/.
        models_dir: Path to models/ (contains scaler.pkl).

    Returns:
        Tuple (X_train_scaled, X_test_scaled, y_train, y_test).

    Raises:
        FileNotFoundError: If any required file is missing.
    """
    required = [
        data_dir   / "X_train.csv",
        data_dir   / "X_test.csv",
        data_dir   / "y_train.csv",
        data_dir   / "y_test.csv",
        models_dir / "scaler.pkl",
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}\n"
                "Run  python src/preprocessing/preprocess_data.py  first."
            )

    X_train = pd.read_csv(data_dir / "X_train.csv")
    X_test  = pd.read_csv(data_dir / "X_test.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv").squeeze()
    y_test  = pd.read_csv(data_dir / "y_test.csv").squeeze()

    scaler      = joblib.load(models_dir / "scaler.pkl")
    X_train_sc  = scaler.transform(X_train)
    X_test_sc   = scaler.transform(X_test)

    return X_train_sc, X_test_sc, y_train.values, y_test.values


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    name:    str,
    model,
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
) -> dict:
    """Train a single model and return its evaluation metrics.

    Performs 5-fold cross-validation on the training set, then evaluates
    on the held-out test set.

    Args:
        name:    Human-readable model name.
        model:   Unfitted scikit-learn estimator.
        X_train: Scaled training features.
        X_test:  Scaled test features.
        y_train: Encoded training labels.
        y_test:  Encoded test labels.

    Returns:
        Dictionary with keys: model_name, cv_mean, cv_std,
        test_accuracy, precision, recall, f1.
    """
    print(f"  Training {name} ...", end=" ", flush=True)

    # 5-fold cross-validation on training data
    cv_scores = cross_val_score(model, X_train, y_train, cv=CV_FOLDS, scoring="accuracy")

    # Final fit on full training set
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    result = {
        "model_name":    name,
        "cv_mean":       round(cv_scores.mean(), 4),
        "cv_std":        round(cv_scores.std(),  4),
        "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision":     round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "recall":        round(recall_score(   y_test, y_pred, average="weighted", zero_division=0), 4),
        "f1_score":      round(f1_score(       y_test, y_pred, average="weighted", zero_division=0), 4),
    }

    print(f"done  (test acc: {result['test_accuracy']:.4f})")
    return result


def train_all_models(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
) -> tuple:
    """Train every model in MODELS and collect their results.

    Args:
        X_train: Scaled training features.
        X_test:  Scaled test features.
        y_train: Encoded training labels.
        y_test:  Encoded test labels.

    Returns:
        Tuple (results_df, fitted_models) where results_df is a DataFrame
        sorted by test_accuracy descending and fitted_models is a dict of
        {name: fitted_estimator}.
    """
    results        = []
    fitted_models  = {}

    for name, model in MODELS.items():
        metrics = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        results.append(metrics)
        fitted_models[name] = model

    results_df = (
        pd.DataFrame(results)
        .sort_values("test_accuracy", ascending=False)
        .reset_index(drop=True)
    )
    # Rank starts at 1
    results_df.index = results_df.index + 1

    return results_df, fitted_models


# ---------------------------------------------------------------------------
# Saving outputs
# ---------------------------------------------------------------------------

def save_results(results_df: pd.DataFrame, out_dir: Path) -> None:
    """Save the model comparison table to a CSV file.

    Args:
        results_df: DataFrame of model metrics sorted by test accuracy.
        out_dir:    Directory where model_comparison.csv will be written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model_comparison.csv"
    results_df.to_csv(path, index_label="rank")
    print(f"\n  Saved comparison table : {path}")


def save_best_model(
    results_df:    pd.DataFrame,
    fitted_models: dict,
    models_dir:    Path,
    out_dir:       Path,
) -> str:
    """Serialise the best model and record its name to a text file.

    The best model is the one with the highest test_accuracy (top row
    after sorting).

    Args:
        results_df:    Sorted model comparison DataFrame.
        fitted_models: Dict of {name: fitted_estimator}.
        models_dir:    Directory where best_model.pkl will be saved.
        out_dir:       Directory where best_model.txt will be saved.

    Returns:
        Name of the best model.
    """
    best_name  = results_df.iloc[0]["model_name"]
    best_model = fitted_models[best_name]

    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, models_dir / "best_model.pkl")
    (out_dir / "best_model.txt").write_text(best_name, encoding="utf-8")

    print(f"  Saved best model       : models/best_model.pkl  ({best_name})")
    print(f"  Saved best model name  : reports/generated/best_model.txt")

    return best_name


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def print_comparison(results_df: pd.DataFrame) -> None:
    """Print the model comparison table to the console.

    Args:
        results_df: Sorted model comparison DataFrame.
    """
    sep = "=" * 75
    print(f"\n{sep}")
    print("  MODEL COMPARISON  (sorted by test accuracy)")
    print(sep)
    print(
        f"  {'Rank':<5} {'Model':<22} {'CV Mean':>8} {'CV Std':>8} "
        f"{'Test Acc':>9} {'Precision':>10} {'Recall':>8} {'F1':>8}"
    )
    print("-" * 75)
    for rank, row in results_df.iterrows():
        print(
            f"  {rank:<5} {row['model_name']:<22} {row['cv_mean']:>8.4f} "
            f"{row['cv_std']:>8.4f} {row['test_accuracy']:>9.4f} "
            f"{row['precision']:>10.4f} {row['recall']:>8.4f} {row['f1_score']:>8.4f}"
        )
    print(f"{sep}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """Run the full model training and comparison pipeline."""
    try:
        print("\nLoading processed data ...")
        X_train, X_test, y_train, y_test = load_splits(PROCESSED_DATA_DIR, MODELS_DIR)
        print(f"  X_train : {X_train.shape}   X_test : {X_test.shape}\n")

        print("Training models ...")
        results_df, fitted_models = train_all_models(X_train, X_test, y_train, y_test)

        print_comparison(results_df)

        print("Saving outputs ...")
        save_results(results_df, GENERATED_DIR)
        best_name = save_best_model(results_df, fitted_models, MODELS_DIR, GENERATED_DIR)

        print(f"\n  Best model: {best_name}")
        print("  Inference note: apply models/scaler.pkl before calling best_model.pkl.predict()\n")

    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
