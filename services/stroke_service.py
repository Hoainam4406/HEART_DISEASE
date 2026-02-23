"""
Stroke risk prediction using CatBoost. Accepts partial input; missing features as -1.
Maps heart-form inputs to stroke features for initial assessment.
Input normalization maps UI-friendly keys and string values to model-expected names and codes.
"""
import pandas as pd
import numpy as np
import shap
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from pathlib import Path
from services.model_loader import load_stroke_model

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_STROKE = pd.read_csv(BASE_DIR / "healthcare-dataset-stroke-data.csv")
y = DATA_STROKE["stroke"]
X = DATA_STROKE.drop(["stroke", "id"], axis=1)

if X["bmi"].dtype == "object":
    X["bmi"] = X["bmi"].replace("N/A", -1)
    X["bmi"] = pd.to_numeric(X["bmi"], errors="coerce").fillna(-1)
else:
    X["bmi"] = X["bmi"].fillna(-1)

FEATURE_ORDER = [
    "gender", "age", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "avg_glucose_level", "bmi", "smoking_status",
]

categorical_cols = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(
    X_balanced,
    y_balanced,
    test_size=0.2,
    random_state=42,
    stratify=y_balanced,
)

X_train_filled = X_train.copy()
X_train_filled = X_train_filled.replace(-1, np.nan)
TRAIN_MEDIANS = X_train_filled.median()
X_train_filled = X_train_filled.fillna(TRAIN_MEDIANS)

bg_size = min(300, len(X_train_filled))
BACKGROUND_DATA = (
    X_train_filled.sample(n=bg_size, random_state=42)
    if bg_size > 0
    else X_train_filled
)

CATEGORICAL_FEATURES = [
    "gender", "ever_married", "work_type", "Residence_type", "smoking_status",
]

# UI/key alias -> model feature name (so valid inputs are not treated as missing)
KEY_ALIASES = {
    "residence_type": "Residence_type",
    "avg_glucose": "avg_glucose_level",
}

# Categorical string values -> model code (from catboost_metadata.json preprocessing)
CATEGORICAL_VALUE_MAP = {
    "ever_married": {"No": 0, "Yes": 1},
    "work_type": {
        "Govt_job": 0, "Never_worked": 1, "Private": 2,
        "Self-employed": 3, "children": 4,
    },
    "Residence_type": {"Rural": 0, "Urban": 1},
    "smoking_status": {
        "Unknown": 0, "formerly smoked": 1, "never smoked": 2, "smokes": 3,
    },
}

_resources = load_stroke_model()
model = _resources["model"]
features = _resources["features"]

explainer = shap.TreeExplainer(model, data=BACKGROUND_DATA)

def normalize_stroke_input(input_dict: dict) -> dict:
    """
    Map UI-friendly keys to model-expected feature names and encode categorical strings.
    Returns a new dict with model keys and numeric values; unchanged keys pass through.
    """
    # 1) Key normalization
    normalized = {}
    for k, v in input_dict.items():
        model_key = KEY_ALIASES.get(k, k)
        normalized[model_key] = v

    # 2) Value normalization for categoricals (string -> model code)
    for feat in CATEGORICAL_FEATURES:
        if feat not in normalized:
            continue
        val = normalized[feat]
        if isinstance(val, str):
            mapping = CATEGORICAL_VALUE_MAP.get(feat, {})
            normalized[feat] = mapping.get(val, -1)

    return normalized


def predict_stroke(input_dict: dict) -> dict:
    """
    Predict stroke risk. Missing or invalid features become -1 and are listed in missing_features.
    Input is normalized (keys and categorical values) before building the feature vector.
    """
    input_dict = normalize_stroke_input(input_dict)

    X = []
    missing_features = []

    for f in features:
        val = input_dict.get(f, None)
        if val in (None, -1):
            if f not in missing_features:
                missing_features.append(f)
            X.append(float(TRAIN_MEDIANS.get(f, 0.0)))
            continue
        try:
            val_f = float(val)
        except (TypeError, ValueError):
            if f not in missing_features:
                missing_features.append(f)
            val_f = float(TRAIN_MEDIANS.get(f, 0.0))
        X.append(val_f)

    X = np.array([X], dtype=np.float32)
    prob = float(model.predict_proba(X)[0][1])

    # --- SHAP explanation ---
    shap_values = explainer.shap_values(X)

    # Binary classification: extract class 1 (Stroke)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # class = stroke

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        base_value = float(expected[1])  # class 1
    else:
        base_value = float(expected)

    feature_contribution = {
        f: float(v)
        for f, v in zip(features, shap_values[0])
        if f not in missing_features
    }

    if prob >= 0.7:
        risk_level = "Cao"
    elif prob >= 0.4:
        risk_level = "Trung bình"
    else:
        risk_level = "Thấp"

    return {
        "disease": "stroke",
        "risk": prob,
        "risk_level": risk_level,
        "inputs_used": input_dict,
        "missing_features": sorted(set(missing_features)),
        "xai": {
            "feature_contribution": feature_contribution,
            "base_value": base_value
        }
    }


def map_heart_to_stroke(user_input: dict, heart_risk: float) -> dict:
    """
    Map heart-form input to stroke feature dict. Missing values set to -1.
    hypertension inferred from resting BP; heart_disease from heart_risk threshold.
    """
    age = user_input.get("age", -1)
    sex = user_input.get("sex", -1)
    gender = sex if sex in [0, 1] else -1
    resting_bp = user_input.get("trestbps", -1)
    glucose = user_input.get("Glucose", -1)

    if resting_bp != -1:
        hypertension = 1 if resting_bp >= 140 else 0
    else:
        hypertension = -1
    heart_disease = 1 if heart_risk >= 0.5 else 0

    return {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": -1,
        "work_type": -1,
        "Residence_type": -1,
        "avg_glucose_level": glucose,
        "bmi": -1,
        "smoking_status": -1,
    }
