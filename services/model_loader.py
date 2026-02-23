"""
Load persisted ML models and metadata. Paths point to models/ (read-only).
Uses st.cache_resource so models are loaded once per session.
"""
import json
import joblib
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent


@st.cache_resource
def load_heart_model():
    """Load heart RandomForest model, StandardScaler, and feature list from metadata."""
    model = joblib.load(BASE_DIR / "models/heart/rf_heart_model.pkl")
    scaler_path = BASE_DIR / "models/heart/scaler_heart.pkl"
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None
    
    # Try to load metadata, use defaults if not found
    metadata_path = BASE_DIR / "models/heart/rf_heart_config.json"
    if metadata_path.exists():
        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)
        if "training" in metadata and "feature_names" in metadata["training"]:
            features = metadata["training"]["feature_names"]
        else:
            features = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
    else:
        features = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
    
    return {"model": model, "scaler": scaler, "features": features}


@st.cache_resource
def load_diabetes_model():
    """Load diabetes XGBoost model and feature list. No scaler (tree-based)."""
    model = joblib.load(BASE_DIR / "models/diabetes/diabetes_xgb_model.pkl")
    
    # Default features if metadata not found
    default_features = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
    
    metadata_path = BASE_DIR / "models/diabetes/diabetes_xgb_model.json"
    if metadata_path.exists():
        try:
            with open(metadata_path, encoding="utf-8") as f:
                content = f.read().strip()
                if content and content != "```json" and content != "```":
                    metadata = json.loads(content)
                    if "features" in metadata and "feature_names" in metadata["features"]:
                        features = metadata["features"]["feature_names"]
                    else:
                        features = default_features
                else:
                    features = default_features
        except (json.JSONDecodeError, IOError):
            features = default_features
    else:
        features = default_features
    
    return {
        "model": model,
        "scaler": None,
        "features": features,
        "metadata": {},
    }


@st.cache_resource
def load_stroke_model():
    """Load stroke CatBoost model, label encoders, and feature list."""
    model = joblib.load(BASE_DIR / "models/stroke/stroke_xgb_model.pkl")
    
    # Try to load label encoders, use empty dict if not found
    label_encoders_path = BASE_DIR / "models/stroke/label_encoders.pkl"
    if label_encoders_path.exists():
        label_encoders = joblib.load(label_encoders_path)
    else:
        label_encoders = {}
    
    # Default features if metadata not found
    default_features = ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type", "Residence_type", "avg_glucose_level", "bmi", "smoking_status"]
    
    metadata_path = BASE_DIR / "models/stroke/stroke_xgb_model.json"
    if metadata_path.exists():
        try:
            with open(metadata_path, encoding="utf-8") as f:
                content = f.read().strip()
                if content and content != "```json" and content != "```":
                    metadata = json.loads(content)
                    if "features" in metadata and "feature_names" in metadata["features"]:
                        features = metadata["features"]["feature_names"]
                    else:
                        features = default_features
                else:
                    features = default_features
        except (json.JSONDecodeError, IOError):
            features = default_features
    else:
        features = default_features
    
    return {
        "model": model,
        "scaler": None,
        "label_encoders": label_encoders,
        "features": features,
        "metadata": {},
    }
