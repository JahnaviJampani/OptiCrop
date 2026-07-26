# 🌾 OptiCrop: Smart Agricultural Production Optimization Engine

> An AI/ML-powered agricultural decision-support system that recommends the most
> suitable crop based on soil nutrient levels and environmental conditions.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Key Features](#4-key-features)
5. [Use Cases](#5-use-cases)
6. [System Architecture / Project Flow](#6-system-architecture--project-flow)
7. [Machine Learning Workflow](#7-machine-learning-workflow)
8. [Dataset Description](#8-dataset-description)
9. [Exploratory Data Analysis](#9-exploratory-data-analysis)
10. [Data Preprocessing](#10-data-preprocessing)
11. [Models Compared](#11-models-compared)
12. [Model Performance](#12-model-performance)
13. [Application Screenshots](#13-application-screenshots)
14. [Project Structure](#14-project-structure)
15. [Installation and Setup](#15-installation-and-setup)
16. [How to Run](#16-how-to-run)
17. [Example Prediction](#17-example-prediction)
18. [Limitations](#18-limitations)
19. [Future Enhancements](#19-future-enhancements)
20. [Ethical and Responsible Use](#20-ethical-and-responsible-use)
21. [Dataset Attribution](#21-dataset-attribution)
22. [License](#22-license)

---

## 1. Project Overview

OptiCrop is a machine learning–powered agricultural decision-support system built
with Python, scikit-learn, and Flask. It accepts seven soil and environmental
measurements as input and recommends the most suitable crop from a set of 22
common crops.

The system is designed to assist farmers, agronomists, and agricultural
researchers in making more informed, data-driven planting decisions. It does not
replace local agronomic expertise — it complements it by surfacing patterns
learned from a structured crop recommendation dataset.

---

## 2. Problem Statement

Selecting the wrong crop for a given set of soil and climate conditions leads to
reduced harvests, wasted inputs, and economic loss for farming households.
Many smallholder farmers lack access to soil testing services or agronomic
advisory support, making planting decisions largely intuitive.

OptiCrop addresses this gap by providing an accessible, data-driven tool that
maps measurable soil and environmental parameters to crop suitability — making
agronomic knowledge more accessible through a simple web interface.

---

## 3. Project Objectives

- Train and evaluate multiple classification models on a labelled crop
  recommendation dataset.
- Identify the best-performing model based on test accuracy, precision, recall,
  and F1-score.
- Build a reusable prediction service that validates inputs and returns a crop
  recommendation with a confidence score.
- Deliver the system as a responsive Flask web application.
- Maintain a clean, reproducible project structure suitable for extension and
  further research.

---

## 4. Key Features

| Feature | Description |
|---|---|
| Crop recommendation | Predicts the most suitable crop from 7 soil and climate inputs |
| Confidence score | Reports the model's predicted probability for the recommended crop |
| Probability breakdown | Displays the top-5 class probabilities for every prediction |
| Input summary | Echoes the submitted values alongside the result for easy review |
| Input validation | Rejects out-of-range or non-numeric values with clear error messages |
| Responsive UI | Works on desktop and mobile browsers without external dependencies |
| Reproducible pipeline | Fixed `random_state=42` and stratified splits throughout |

---

## 5. Use Cases

### Smart Crop Recommendation for Farmers

A farmer collects a basic soil test result (N, P, K, pH) and records local
temperature, humidity, and average rainfall. They enter these values into
OptiCrop and receive an immediate, data-driven crop recommendation along with
the model's confidence level — helping them decide what to plant before the
growing season begins.

### Crop Suitability and Environmental Assessment

An agronomist can use OptiCrop to assess whether a specific set of field
conditions is well-suited to a target crop by observing where that crop ranks
in the probability breakdown. A low probability for the intended crop signals
that current conditions may not be optimal and warrants further investigation.

### Agricultural Research and Policy Planning

Researchers and policy planners can use the EDA outputs (`reports/figures/`) and
the model comparison report (`reports/generated/model_comparison.csv`) to
understand which soil and climate features are most predictive of crop type,
and to identify clusters of growing conditions that favour particular crops.

---

## 6. System Architecture / Project Flow

```
Raw Dataset (CSV)
       │
       ▼
┌─────────────────────┐
│  EDA & Analysis     │  src/data/analyze_dataset.py
│  (reports/figures/) │
└─────────────────────┘
       │
       ▼
┌─────────────────────┐
│  Preprocessing      │  src/preprocessing/preprocess_data.py
│  Train/test split   │
│  StandardScaler fit │
│  LabelEncoder fit   │
└─────────────────────┘
       │
       ▼
┌─────────────────────┐
│  Model Training     │  src/models/train_models.py
│  5-fold CV          │
│  Model comparison   │
│  Best model saved   │
└─────────────────────┘
       │
       ▼
┌─────────────────────┐
│  Prediction Service │  src/models/predict.py
│  Input validation   │
│  Confidence score   │
└─────────────────────┘
       │
       ▼
┌─────────────────────┐
│  Flask Web App      │  app/app.py
│  Form input         │
│  Result display     │
└─────────────────────┘
```

---

## 7. Machine Learning Workflow

```
1. Load raw CSV
        │
2. Validate columns
        │
3. Separate X (features) and y (target)
        │
4. Stratified 80/20 train-test split
        │
5. Fit StandardScaler on X_train → transform X_train and X_test
        │
6. Fit LabelEncoder on y_train  → transform y_train and y_test
        │
7. Train five classifiers on scaled X_train
        │
8. Evaluate each on X_test: accuracy, precision, recall, F1
        │
9. 5-fold cross-validation on X_train for each model
        │
10. Select best model by test accuracy → save best_model.pkl
        │
11. At inference: validate inputs → scale → predict → decode → return crop name
```

---

## 8. Dataset Description

| Property | Value |
|---|---|
| Source | Kaggle — Atharva Ingle, Crop Recommendation Dataset |
| Total samples | 2,200 |
| Input features | 7 (all numerical) |
| Target classes | 22 crop labels |
| Samples per class | 100 (perfectly balanced) |
| Missing values | 0 |
| Duplicate rows | 0 |

### Input Features

| Feature | Unit | Description |
|---|---|---|
| N | mg/kg | Nitrogen content in soil |
| P | mg/kg | Phosphorus content in soil |
| K | mg/kg | Potassium content in soil |
| temperature | °C | Average air temperature |
| humidity | % | Relative humidity |
| ph | — | Soil pH value |
| rainfall | mm | Average annual rainfall |

### Crop Labels (22 classes)

`apple`, `banana`, `blackgram`, `chickpea`, `coconut`, `coffee`, `cotton`,
`grapes`, `jute`, `kidneybeans`, `lentil`, `maize`, `mango`, `mothbeans`,
`mungbean`, `muskmelon`, `orange`, `papaya`, `pigeonpeas`, `pomegranate`,
`rice`, `watermelon`

---

## 9. Exploratory Data Analysis

EDA is performed by `src/data/analyze_dataset.py` and produces four figures
saved to `reports/figures/`:

| Figure | Description |
|---|---|
| `crop_distribution.png` | Bar chart of sample counts per crop label |
| `feature_distributions.png` | Histograms with KDE for all 7 features |
| `correlation_heatmap.png` | Pearson correlation matrix between features |
| `feature_boxplots.png` | Per-feature value spread broken down by crop label |

Key findings from the EDA:

- The dataset is perfectly balanced — every crop has exactly 100 samples.
- No missing values or duplicate rows were found.
- Features such as K, humidity, and rainfall show wide inter-crop variance,
  making them strong discriminators.
- N, P, and K are moderately correlated with each other.
- Temperature and humidity show distinct ranges for tropical versus temperate
  crops.

---

## 10. Data Preprocessing

Preprocessing is handled by `src/preprocessing/preprocess_data.py`.

**Train-test split**

- Split ratio: 80% training / 20% test
- `random_state=42` for reproducibility
- `stratify=y` to preserve class proportions in both splits
- Result: 1,760 training samples and 440 test samples

**Feature scaling**

- `StandardScaler` is fitted exclusively on `X_train` to prevent data leakage.
- The fitted scaler is then applied to both `X_train` and `X_test`.
- The scaler is saved to `models/scaler.pkl` and must be applied at inference
  time before calling the model.

**Label encoding**

- `LabelEncoder` is fitted on `y_train` only.
- Maps 22 string crop names to integer class indices.
- Saved to `models/label_encoder.pkl` for decoding predictions back to crop
  names.

---

## 11. Models Compared

Five scikit-learn classifiers were trained and evaluated under identical
conditions (scaled features, same train-test split, `random_state=42`):

| # | Model | Notes |
|---|---|---|
| 1 | Logistic Regression | `max_iter=1000` |
| 2 | Decision Tree | Default depth |
| 3 | Random Forest | 100 estimators |
| 4 | K-Nearest Neighbors | Default k=5 |
| 5 | Support Vector Classifier | RBF kernel |

All models were evaluated with 5-fold cross-validation on the training set and
then assessed on the held-out test set.

---

## 12. Model Performance

Results sorted by test accuracy (descending):

| Rank | Model | CV Mean | CV Std | Test Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|---|---|---|
| 1 | **Random Forest** | 0.9932 | 0.0043 | **0.9955** | 0.9957 | 0.9955 | 0.9955 |
| 2 | SVC | 0.9761 | 0.0075 | 0.9841 | 0.9856 | 0.9841 | 0.9840 |
| 3 | Decision Tree | 0.9847 | 0.0071 | 0.9795 | 0.9806 | 0.9795 | 0.9794 |
| 4 | KNN | 0.9653 | 0.0075 | 0.9795 | 0.9804 | 0.9795 | 0.9793 |
| 5 | Logistic Regression | 0.9676 | 0.0113 | 0.9727 | 0.9740 | 0.9727 | 0.9725 |

> Precision, Recall, and F1 are weighted averages across all 22 classes.
> CV metrics are computed on the training set using 5-fold cross-validation.

**Selected model: Random Forest**

Random Forest achieved the highest test accuracy (99.55%) and the lowest
cross-validation standard deviation (0.0043), indicating both strong performance
and consistent generalisation across folds. The saved model is located at
`models/best_model.pkl`.

---

## 13. Application Screenshots

> Screenshots will be added after deployment. Placeholder locations are shown
> below.

**Home — Input Form**

```
[ Screenshot: app/static/images/screenshot_form.png ]
```

**Result — Crop Recommendation with Confidence**

```
[ Screenshot: app/static/images/screenshot_result.png ]
```

**Result — Input Summary and Probability Breakdown**

```
[ Screenshot: app/static/images/screenshot_probabilities.png ]
```

---

## 14. Project Structure

```
OptiCrop/
│
├── data/
│   ├── raw/                        # Original dataset CSV
│   └── processed/                  # Train/test splits (CSV)
│
├── notebooks/                      # Jupyter notebooks (EDA, experiments)
│
├── src/
│   ├── data/
│   │   ├── download_dataset.py     # Downloads crop_recommendation.csv
│   │   └── analyze_dataset.py      # EDA and visualisation
│   ├── preprocessing/
│   │   └── preprocess_data.py      # Splitting, scaling, encoding
│   ├── models/
│   │   ├── train_models.py         # Trains and compares 5 classifiers
│   │   └── predict.py              # Reusable prediction service
│   ├── recommendations/            # Reserved for future suitability logic
│   └── utils/                      # Shared helper utilities
│
├── models/
│   ├── best_model.pkl              # Fitted RandomForestClassifier
│   ├── scaler.pkl                  # Fitted StandardScaler
│   └── label_encoder.pkl           # Fitted LabelEncoder
│
├── app/
│   ├── app.py                      # Flask application
│   ├── templates/
│   │   └── index.html              # Main dashboard template
│   └── static/
│       ├── css/style.css           # Application stylesheet
│       ├── js/                     # Reserved for future JS
│       └── images/                 # Screenshots and assets
│
├── reports/
│   ├── figures/                    # EDA plots (PNG)
│   └── generated/
│       ├── model_comparison.csv    # Full metrics table
│       └── best_model.txt          # Name of the selected model
│
├── tests/                          # Unit and integration tests
├── docs/                           # Extended documentation
│
├── config.py                       # Centralised path and schema constants
├── requirements.txt                # Pinned Python dependencies
├── .gitignore
└── README.md
```

---

## 15. Installation and Setup

**Prerequisites**

- Python 3.9 or higher
- `pip`

**Step 1 — Clone the repository**

```bash
git clone https://github.com/<your-username>/OptiCrop.git
cd OptiCrop
```

**Step 2 — Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

**Step 3 — Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4 — Place the dataset**

Download `crop_recommendation.csv` and place it at:

```
data/raw/crop_recommendation.csv
```

Alternatively, run the download script (requires an internet connection):

```bash
python src/data/download_dataset.py
```

---

## 16. How to Run

Run each step from the project root (`OptiCrop/`).

**Step 1 — Exploratory Data Analysis**

```bash
python src/data/analyze_dataset.py
```

Outputs four PNG figures to `reports/figures/`.

**Step 2 — Preprocess the dataset**

```bash
python src/preprocessing/preprocess_data.py
```

Saves train/test CSVs to `data/processed/` and fitted artifacts to `models/`.

**Step 3 — Train and compare models**

```bash
python src/models/train_models.py
```

Saves `models/best_model.pkl` and `reports/generated/model_comparison.csv`.

**Step 4 — Test the prediction service**

```bash
python src/models/predict.py
```

Runs a quick prediction test and prints the result to the console.

**Step 5 — Launch the web application**

```bash
python app/app.py
```

Open your browser and navigate to:

```
http://127.0.0.1:5000
```

---

## 17. Example Prediction

**Input values:**

| Feature | Value |
|---|---|
| Nitrogen (N) | 90 mg/kg |
| Phosphorus (P) | 42 mg/kg |
| Potassium (K) | 43 mg/kg |
| Temperature | 20.8 °C |
| Humidity | 82.0 % |
| Soil pH | 6.5 |
| Rainfall | 202.9 mm |

**Output:**

```
Recommended Crop : rice
Confidence       : 90.00%
```

**Python API:**

```python
from src.models.predict import predict_crop, predict_crop_with_details

# Simple prediction
crop = predict_crop(N=90, P=42, K=43, temperature=20.8,
                    humidity=82.0, ph=6.5, rainfall=202.9)
# → "rice"

# Detailed prediction with confidence and probabilities
details = predict_crop_with_details(N=90, P=42, K=43, temperature=20.8,
                                    humidity=82.0, ph=6.5, rainfall=202.9)
# → {
#       "crop":          "rice",
#       "confidence":    90.0,
#       "probabilities": {"apple": 0.0, "rice": 90.0, ...}
#   }
```

---

## 18. Limitations

- **Dataset scope:** The model is trained on a single public dataset of 2,200
  samples covering 22 crops. Performance on crops or growing regions not
  represented in the training data is unknown.

- **No yield prediction:** OptiCrop recommends which crop is most suitable for
  given conditions — it does not predict yield, profit, or market outcomes.

- **Static model:** The model does not update automatically as new data becomes
  available. Retraining is required to incorporate new observations.

- **Sensor accuracy dependency:** Prediction quality depends entirely on the
  accuracy of the input measurements. Inaccurate soil tests or weather readings
  will produce unreliable recommendations.

- **No temporal or spatial context:** The model does not account for seasonal
  variation, crop rotation history, pest pressure, irrigation availability, or
  geographic location.

- **Balanced training data:** Each of the 22 crops has exactly 100 samples.
  Real-world crop distributions are not uniform, which may affect how well the
  model generalises to imbalanced field scenarios.

---

## 19. Future Enhancements

- **Crop suitability assessment:** Add a second mode that evaluates whether a
  user-selected crop is suitable for the entered conditions, rather than only
  recommending the top crop.
- **Expanded dataset:** Incorporate additional data sources to cover more crops,
  regions, and seasonal variation.
- **Hyperparameter tuning:** Apply `GridSearchCV` or `RandomizedSearchCV` to
  optimise model parameters beyond defaults.
- **Explainability:** Integrate SHAP or feature importance visualisations to
  explain individual predictions to end users.
- **REST API:** Expose the prediction service as a JSON REST endpoint for
  integration with mobile apps or third-party platforms.
- **User accounts and history:** Allow users to save and review past predictions
  over time.
- **Multilingual support:** Translate the interface for farmers in non-English
  speaking regions.

---

## 20. Ethical and Responsible Use

OptiCrop is a decision-support tool, not a decision-making authority.

- Recommendations are based on statistical patterns in the training dataset and
  should be treated as one input among many — not as a definitive prescription.
- Real agricultural decisions should always incorporate local agronomic
  expertise, current field observations, and knowledge of regional growing
  conditions.
- The system does not guarantee maximum crop yield, profitability, or
  suitability for any specific location.
- Users are responsible for verifying recommendations against local conditions
  before acting on them.
- The training dataset reflects a specific set of crops and conditions. Applying
  the model outside this scope may produce misleading results.

---

## 21. Dataset Attribution

**Dataset:** Crop Recommendation Dataset  
**Author:** Atharva Ingle  
**Source:** [Kaggle — Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)  
**License:** Please refer to the original Kaggle dataset page for licensing terms.

The dataset was not modified. It is used solely for training and evaluating the
OptiCrop machine learning models.

---

## 22. License

This project is licensed under the terms of the [LICENSE](LICENSE) file included
in this repository.

---

*OptiCrop — Helping farmers make smarter planting decisions through data.*
