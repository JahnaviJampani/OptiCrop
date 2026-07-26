"""
predict.py
----------
Reusable prediction service for the OptiCrop crop recommendation system.

Loads the three saved artifacts:
    models/best_model.pkl       — fitted RandomForestClassifier
    models/scaler.pkl           — fitted StandardScaler
    models/label_encoder.pkl    — fitted LabelEncoder

Public API:
    artifacts = load_artifacts()
    crop_name = predict_crop(N, P, K, temperature, humidity, ph, rainfall)

Inference pipeline:
    raw inputs → validate → DataFrame → scale → predict (int) → decode → crop name

Run:
    python src/models/predict.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

# ---------------------------------------------------------------------------
# Resolve project root so config is importable from any working directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import FEATURE_COLUMNS, MODELS_DIR

# ---------------------------------------------------------------------------
# Artifact paths
# ---------------------------------------------------------------------------
MODEL_PATH   = MODELS_DIR / "best_model.pkl"
SCALER_PATH  = MODELS_DIR / "scaler.pkl"
ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"

# ---------------------------------------------------------------------------
# Input validation bounds
# ---------------------------------------------------------------------------
BOUNDS = {
    "N":           (0,    float("inf"), "N must be non-negative."),
    "P":           (0,    float("inf"), "P must be non-negative."),
    "K":           (0,    float("inf"), "K must be non-negative."),
    "temperature": (-50,  70,           "temperature must be between -50 and 70."),
    "humidity":    (0,    100,          "humidity must be between 0 and 100."),
    "ph":          (0,    14,           "ph must be between 0 and 14."),
    "rainfall":    (0,    float("inf"), "rainfall must be non-negative."),
}


# ---------------------------------------------------------------------------
# Artifact loader
# ---------------------------------------------------------------------------

def load_artifacts() -> dict:
    """Load and return the three saved model artifacts.

    Loads best_model.pkl, scaler.pkl, and label_encoder.pkl from the
    models/ directory.

    Returns:
        Dictionary with keys 'model', 'scaler', and 'encoder', each
        holding the corresponding fitted object.

    Raises:
        FileNotFoundError: If any of the three artifact files is missing.
    """
    for path in (MODEL_PATH, SCALER_PATH, ENCODER_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Artifact not found: {path}\n"
                "Run  python src/models/train_models.py  first."
            )

    return {
        "model":   joblib.load(MODEL_PATH),
        "scaler":  joblib.load(SCALER_PATH),
        "encoder": joblib.load(ENCODER_PATH),
    }


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def validate_inputs(
    N:           float,
    P:           float,
    K:           float,
    temperature: float,
    humidity:    float,
    ph:          float,
    rainfall:    float,
) -> None:
    """Validate that all seven inputs are numeric and within allowed ranges.

    Args:
        N:           Nitrogen content in soil (mg/kg).
        P:           Phosphorus content in soil (mg/kg).
        K:           Potassium content in soil (mg/kg).
        temperature: Air temperature in °C.
        humidity:    Relative humidity in %.
        ph:          Soil pH value.
        rainfall:    Annual rainfall in mm.

    Raises:
        TypeError:  If any input is not an int or float.
        ValueError: If any input falls outside its allowed range.
    """
    values = {
        "N": N, "P": P, "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall,
    }

    # Type check — all inputs must be numeric
    for name, value in values.items():
        if not isinstance(value, (int, float)):
            raise TypeError(
                f"'{name}' must be a number, got {type(value).__name__}."
            )

    # Range check — each input must be within its defined bounds
    for name, value in values.items():
        low, high, message = BOUNDS[name]
        if not (low <= value <= high):
            raise ValueError(message)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict_crop(
    N:           float,
    P:           float,
    K:           float,
    temperature: float,
    humidity:    float,
    ph:          float,
    rainfall:    float,
) -> str:
    """Predict the most suitable crop for the given soil and climate inputs.

    Pipeline:
        1. Validate all inputs
        2. Build a single-row DataFrame in the exact feature column order
        3. Scale the row using the fitted StandardScaler
        4. Predict the encoded integer label with the best model
        5. Decode the integer back to a crop name string

    Args:
        N:           Nitrogen content in soil (mg/kg).  Must be >= 0.
        P:           Phosphorus content in soil (mg/kg). Must be >= 0.
        K:           Potassium content in soil (mg/kg).  Must be >= 0.
        temperature: Air temperature in °C.  Range: -50 to 70.
        humidity:    Relative humidity in %.  Range: 0 to 100.
        ph:          Soil pH value.           Range: 0 to 14.
        rainfall:    Annual rainfall in mm.   Must be >= 0.

    Returns:
        Predicted crop name as a string (e.g. "rice", "maize").

    Raises:
        TypeError:        If any input is not numeric.
        ValueError:       If any input is outside its valid range.
        FileNotFoundError: If a required model artifact is missing.
    """
    # Step 1 — validate
    validate_inputs(N, P, K, temperature, humidity, ph, rainfall)

    # Step 2 — build input DataFrame in the exact training column order
    input_df = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=FEATURE_COLUMNS,
    )

    # Step 3 — load artifacts and scale
    artifacts     = load_artifacts()
    input_scaled  = artifacts["scaler"].transform(input_df)

    # Step 4 — predict encoded label
    encoded_label = artifacts["model"].predict(input_scaled)

    # Step 5 — decode to crop name
    crop_name = artifacts["encoder"].inverse_transform(encoded_label)[0]

    return crop_name


# ---------------------------------------------------------------------------
# Detailed prediction
# ---------------------------------------------------------------------------

def predict_crop_with_details(
    N:           float,
    P:           float,
    K:           float,
    temperature: float,
    humidity:    float,
    ph:          float,
    rainfall:    float,
) -> dict:
    """Predict the most suitable crop and return confidence details.

    Extends predict_crop() by also returning the model's predicted
    probability for every crop class, so the caller can display a
    confidence score and a full probability breakdown.

    Pipeline:
        1. Validate all inputs  (reuses validate_inputs)
        2. Build a single-row DataFrame in the exact feature column order
        3. Scale the row using the fitted StandardScaler
        4. Predict the encoded integer label  (model.predict)
        5. Decode the integer back to a crop name  (inverse_transform)
        6. Get per-class probabilities  (model.predict_proba)
        7. Build and return the result dictionary

    Args:
        N:           Nitrogen content in soil (mg/kg).  Must be >= 0.
        P:           Phosphorus content in soil (mg/kg). Must be >= 0.
        K:           Potassium content in soil (mg/kg).  Must be >= 0.
        temperature: Air temperature in °C.  Range: -50 to 70.
        humidity:    Relative humidity in %.  Range: 0 to 100.
        ph:          Soil pH value.           Range: 0 to 14.
        rainfall:    Annual rainfall in mm.   Must be >= 0.

    Returns:
        Dictionary with three keys::

            {
                "crop":          str,   # predicted crop name
                "confidence":    float, # highest class probability * 100
                "probabilities": dict,  # {crop_name: probability_percent}
            }

    Raises:
        TypeError:         If any input is not numeric.
        ValueError:        If any input is outside its valid range.
        FileNotFoundError: If a required model artifact is missing.
    """
    # Step 1 — validate
    validate_inputs(N, P, K, temperature, humidity, ph, rainfall)

    # Step 2 — build input DataFrame in the exact training column order
    input_df = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=FEATURE_COLUMNS,
    )

    # Step 3 — load artifacts and scale
    artifacts    = load_artifacts()
    input_scaled = artifacts["scaler"].transform(input_df)

    # Step 4 — predict encoded label
    encoded_label = artifacts["model"].predict(input_scaled)

    # Step 5 — decode to crop name
    crop_name = artifacts["encoder"].inverse_transform(encoded_label)[0]

    # Step 6 — per-class probabilities from RandomForest
    # predict_proba returns a (1, n_classes) array; take the single row
    proba_row   = artifacts["model"].predict_proba(input_scaled)[0]
    class_names = artifacts["encoder"].classes_          # alphabetically ordered

    # Confidence = probability of the predicted class, expressed as a percentage
    confidence = round(float(proba_row.max()) * 100, 2)

    # Map every class name to its probability percentage, rounded to 2 dp
    probabilities = {
        name: round(float(prob) * 100, 2)
        for name, prob in zip(class_names, proba_row)
    }

    # Step 7 — return structured result
    return {
        "crop":          crop_name,
        "confidence":    confidence,
        "probabilities": probabilities,
    }


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Test inputs — expected output: rice
    test_inputs = {
        "N":           90,
        "P":           42,
        "K":           43,
        "temperature": 20.8,
        "humidity":    82.0,
        "ph":          6.5,
        "rainfall":    202.9,
    }

    print("\n--- OptiCrop Prediction Test ---")
    print("Input values:")
    for feature, value in test_inputs.items():
        print(f"  {feature:<12} : {value}")

    try:
        # --- existing function ---
        result = predict_crop(**test_inputs)
        print(f"\npredict_crop()             : {result}")

        # --- new detailed function ---
        details = predict_crop_with_details(**test_inputs)

        print(f"\npredict_crop_with_details()")
        print(f"  crop        : {details['crop']}")
        print(f"  confidence  : {details['confidence']}%")
        print(f"\n  All class probabilities (sorted by probability):")
        sorted_probs = sorted(
            details["probabilities"].items(),
            key=lambda x: x[1],
            reverse=True,
        )
        for crop, prob in sorted_probs:
            bar = "-" * int(prob / 5)   # simple ASCII bar (each dash = 5%)
            print(f"    {crop:<15} {prob:>6.2f}%  {bar}")

    except (TypeError, ValueError) as e:
        print(f"\n[VALIDATION ERROR] {e}")
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        sys.exit(1)
