"""
Verify that model artifacts load correctly.
Uses same paths as services.model_loader (models/ is read-only).
Run from project root: python check_models.py
"""
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _check(path: Path, name: str) -> None:
    try:
        obj = joblib.load(path)
        print(f"{name}: {type(obj).__name__} OK")
    except Exception as e:
        print(f"{name} Error: {e}")


def main():
    _check(BASE_DIR / "models/heart/rf_heart_disease_model.pkl", "Heart model")
    _check(BASE_DIR / "models/heart/scaler_heart.pkl", "Heart scaler")
    _check(BASE_DIR / "models/stroke/catboost_stroke_model.pkl", "Stroke model")
    _check(BASE_DIR / "models/stroke/label_encoders.pkl", "Stroke label encoders")
    _check(BASE_DIR / "models/diabetes/xgboost_diabetes_model.pkl", "Diabetes model")


if __name__ == "__main__":
    main()
