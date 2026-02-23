import numpy as np
import shap
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

from pathlib import Path
from services.model_loader import load_diabetes_model

BASE_DIR = Path(__file__).resolve().parent.parent
data = pd.read_csv(BASE_DIR / "diabetes.csv")

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Train-test split with stratification (WITHOUT SMOTE balancing)
# This preserves the natural class distribution and uses stratified sampling
# to ensure both train and test sets maintain the class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

FEATURE_ORDER = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]

X_train_filled = X_train.copy()
TRAIN_MEDIANS = X_train_filled.median()
X_train_filled = X_train_filled.fillna(TRAIN_MEDIANS)

bg_size = min(300, len(X_train_filled))
BACKGROUND_DATA = (
    X_train_filled.sample(n=bg_size, random_state=42)
    if bg_size > 0
    else X_train_filled
)

_resources = load_diabetes_model()
model = _resources["model"]
features = _resources["features"]

explainer = shap.TreeExplainer(model, data=BACKGROUND_DATA)

def predict_diabetes(input_dict: dict) -> dict:
    X = []
    missing_features = []

    for f in FEATURE_ORDER:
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

    shap_values = explainer.shap_values(X)
    
    # Binary classification: extract class 1 (Has Diabetes)
    if isinstance(shap_values, list):
        shap_sample = shap_values[1][0]  # class 1, sample 0
    else:
        shap_sample = shap_values[0]
    
    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        base_value = float(expected[1])  # class 1
    else:
        base_value = float(expected)

    feature_contribution = {
        f: float(v)
        for f, v in zip(FEATURE_ORDER, shap_sample)
        if f not in missing_features
    }

    risk_level = "Cao" if prob >= 0.7 else "Trung bình" if prob >= 0.4 else "Thấp"

    return {
        "disease": "diabetes",
        "risk": prob,
        "risk_level": risk_level,
        "inputs_used": input_dict,
        "missing_features": sorted(set(missing_features)),
        "xai": {
            "method": "shap",
            "feature_contribution": feature_contribution,
            "base_value": base_value,
        },
    }

def map_heart_to_diabetes(user_input: dict) -> dict:
    """
    Map heart-form input to diabetes feature dict.
    """
    age = user_input.get("age", -1)
    glucose = user_input.get("Glucose", -1)
    resting_bp = user_input.get("trestbps", -1)

    return {
        "Age": age,
        "Glucose": glucose,
        "BloodPressure": resting_bp,
        "Pregnancies": -1,
        "SkinThickness": -1,
        "Insulin": -1,
        "BMI": -1,
        "DiabetesPedigreeFunction": -1,
    }