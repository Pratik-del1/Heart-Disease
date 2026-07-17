from fastapi import FastAPI

from .schemas import HeartData
from .predictor import predict

app = FastAPI(
    title="Heart Disease Prediction API",
    version="1.0.0",
    description="Predict whether a patient has heart disease."
)

@app.get("/")
def home():
    return {
        "message": "Heart Disease Prediction API is running."
    }

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }

@app.post("/predict")
def predict_heart(data: HeartData):

    return predict(
        data.model_dump()
    )