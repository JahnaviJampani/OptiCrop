"""
app.py
------
Flask web application for the OptiCrop Smart Agricultural Production
Optimization Engine.

Routes:
    GET  /  — renders the input form
    POST /  — collects form values, calls predict_crop_with_details(), renders result

Run from the project root:
    python app/app.py"""

import sys
from pathlib import Path

from flask import Flask, render_template, request

# ---------------------------------------------------------------------------
# Resolve project root so src/ and config are importable from any location
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict import predict_crop_with_details

# ---------------------------------------------------------------------------
# Flask setup — templates and static folders resolved from project root
# ---------------------------------------------------------------------------
app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "app" / "templates"),
    static_folder=str(PROJECT_ROOT / "app" / "static"),
)

# ---------------------------------------------------------------------------
# Field metadata — drives both rendering and parsing
# ---------------------------------------------------------------------------
FIELDS = [
    {"name": "N",           "label": "Nitrogen (N)",    "unit": "mg/kg", "step": "1",    "min": "0",   "max": "140", "placeholder": "e.g. 90"},
    {"name": "P",           "label": "Phosphorus (P)",  "unit": "mg/kg", "step": "1",    "min": "0",   "max": "145", "placeholder": "e.g. 42"},
    {"name": "K",           "label": "Potassium (K)",   "unit": "mg/kg", "step": "1",    "min": "0",   "max": "205", "placeholder": "e.g. 43"},
    {"name": "temperature", "label": "Temperature",     "unit": "°C",    "step": "0.01", "min": "-50", "max": "70",  "placeholder": "e.g. 20.8"},
    {"name": "humidity",    "label": "Humidity",        "unit": "%",     "step": "0.01", "min": "0",   "max": "100", "placeholder": "e.g. 82.0"},
    {"name": "ph",          "label": "Soil pH",         "unit": "pH",    "step": "0.01", "min": "0",   "max": "14",  "placeholder": "e.g. 6.5"},
    {"name": "rainfall",    "label": "Rainfall",        "unit": "mm",    "step": "0.01", "min": "0",   "max": "300", "placeholder": "e.g. 202.9"},
]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    """Render the crop recommendation form and handle predictions.

    GET:  Renders an empty form.
    POST: Parses inputs, calls predict_crop_with_details(), and renders
          the crop name, confidence score, full probability breakdown,
          and an input summary — or an error message if inputs are invalid.
    """
    prediction  = None   # full dict from predict_crop_with_details()
    error       = None
    values      = {}     # echoes raw string inputs back into the form on error
    floats      = {}     # parsed float values passed to the summary card

    if request.method == "POST":
        try:
            # Collect raw strings from the form
            values = {f["name"]: request.form.get(f["name"], "").strip()
                      for f in FIELDS}

            # Reject submission if any field is empty
            empty = [name for name, val in values.items() if val == ""]
            if empty:
                raise ValueError(f"Please fill in all fields: {', '.join(empty)}.")

            floats = {name: float(val) for name, val in values.items()}

            # Returns {"crop": str, "confidence": float, "probabilities": dict}
            prediction = predict_crop_with_details(**floats)

        except ValueError as e:
            error = str(e)
        except FileNotFoundError as e:
            error = f"Model artifact missing — {e}"
        except Exception as e:
            error = f"Unexpected error: {e}"

    return render_template(
        "index.html",
        fields=FIELDS,
        prediction=prediction,
        error=error,
        values=values,
        floats=floats,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5000,debug=false)
