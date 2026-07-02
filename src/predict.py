import pandas as pd
import joblib
from . import config


def load_model():
    model = joblib.load(config.MODELS_DIR / "RandomForest.pkl")
    scaler = None
    if (config.MODELS_DIR / "scaler.pkl").exists():
        scaler = joblib.load(config.MODELS_DIR / "scaler.pkl")
    print(f"[OK] Model loaded")
    return model, scaler


def predict(model, X, scaler=None):
    if scaler:
        X = pd.DataFrame(scaler.transform(X), columns=X.columns)
    return model.predict(X)
