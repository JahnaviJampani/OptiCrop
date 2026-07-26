from pathlib import Path

# Project root — always resolves correctly regardless of working directory
BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------
RAW_DATA_DIR       = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# ---------------------------------------------------------------------------
# Model paths
# ---------------------------------------------------------------------------
MODELS_DIR = BASE_DIR / "models"

# ---------------------------------------------------------------------------
# Report paths
# ---------------------------------------------------------------------------
FIGURES_DIR   = BASE_DIR / "reports" / "figures"
GENERATED_DIR = BASE_DIR / "reports" / "generated"

# ---------------------------------------------------------------------------
# App paths
# ---------------------------------------------------------------------------
TEMPLATES_DIR = BASE_DIR / "app" / "templates"
STATIC_DIR    = BASE_DIR / "app" / "static"

# ---------------------------------------------------------------------------
# Dataset schema
# ---------------------------------------------------------------------------
FEATURE_COLUMNS = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]

TARGET_COLUMN = "label"
