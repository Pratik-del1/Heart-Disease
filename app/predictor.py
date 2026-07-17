import joblib
import pandas as pd

from src.config import MODEL_PATH
from src.feature_engineering import feature_engineering

pipeline = joblib.load(MODEL_PATH)

def predict(data: dict):

    df = pd.DataFrame([data])
    df = feature_engineering(df)
    prediction = pipeline.predict(df)[0]
    probability = pipeline.predict_proba(df)[0][1]

    return {
        "prediction": int(prediction),
        "probability": round(float(probability), 4)
    }