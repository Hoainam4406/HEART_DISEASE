"""
Heart disease risk prediction using RandomForest and StandardScaler.
Expects input dict with keys matching training feature names; missing filled with 0.
"""
import numpy as np
import shap

from services.model_loader import load_heart_model

_resources = load_heart_model()
model = _resources["model"]
scaler = _resources["scaler"]
features = _resources["features"]

explainer = shap.TreeExplainer(model)

def predict_heart(input_dict: dict) -> dict:
    """
    Predict heart disease probability. Returns risk, risk_level, and optional XAI.
    Input keys should match training features; missing/ invalid values become 0 and are listed in missing_features.
    """
    X_values = []
    missing = []

    for f in features:
        if f in input_dict:
            try:
                X_values.append(float(input_dict[f]))
            except (ValueError, TypeError):
                X_values.append(0.0)
                missing.append(f)
        else:
            X_values.append(0.0)
            missing.append(f)

    X = np.array([X_values], dtype=np.float32)
    X_scaled = scaler.transform(X)
    prob = float(model.predict_proba(X_scaled)[0, 1])

    shap_vals = explainer.shap_values(X_scaled)
    expected = explainer.expected_value

    # Binary classification: extract class 1 (Has Heart Disease)
    if isinstance(shap_vals, list):
        shap_values = shap_vals[1][0]  # class 1, sample 0
    else:
        shap_values = shap_vals[0]

    # Base value corresponding to class 1
    if isinstance(expected, (list, np.ndarray)):
        base_value = expected[1]  # class 1
    else:
        base_value = expected

    feature_contribution = dict(zip(features, shap_values))


    if prob >= 0.6:
        level = "Cao"
    elif prob >= 0.3:
        level = "Trung bình"
    else:
        level = "Thấp"

    return {
        "disease": "heart",
        "risk": prob,
        "risk_level": level,
        "inputs_used": input_dict,
        "missing_features": missing,
        "xai": {
            "feature_contribution": feature_contribution,
            "base_value": float(base_value)
        }
    }
