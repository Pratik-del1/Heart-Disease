# ❤️ Heart Disease Prediction

An end-to-end Machine Learning project that predicts the likelihood of heart disease using patient health information.

The project demonstrates the complete ML lifecycle, including data preprocessing, feature engineering, model training, hyperparameter tuning, model evaluation, REST API deployment with FastAPI, and containerization using Docker.

---

## Features

- Exploratory Data Analysis (EDA)
- Feature Engineering
- Scikit-learn Pipeline
- Hyperparameter Tuning using RandomizedSearchCV
- Model Evaluation
- FastAPI REST API
- Interactive Swagger Documentation
- Docker Support
- Modular Project Structure

---

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Pydantic
- Uvicorn
- Docker
- Matplotlib
- Seaborn
- Joblib

---

## Project Structure

```text
heart-disease-prediction/
│
├── app/
│   ├── main.py
│   ├── predictor.py
│   └── schemas.py
│
├── data/
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── config.py
│   ├── feature_engineering.py
│   ├── pipeline.py
│   ├── train.py
│   └── evaluate.py
│
├── tests/
├── Dockerfile
├── requirements.txt
├── run.py
└── README.md
```

---

## Machine Learning Pipeline

```
Dataset
   │
   ▼
Feature Engineering
   │
   ▼
Train/Test Split
   │
   ▼
ColumnTransformer
   │
   ▼
Random Forest
   │
   ▼
RandomizedSearchCV
   │
   ▼
Best Pipeline
   │
   ▼
FastAPI
   │
   ▼
Docker
```

---

## Model Performance

| Metric | Score |
|---------|-------|
| Accuracy | 88.26% |
| ROC-AUC | 93.78% |

---

## Running Locally

Clone the repository

```bash
git clone https://github.com/Pratik-del1/heart-disease-prediction.git
cd heart-disease-prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run API

```bash
python run.py
```

Swagger documentation

```
http://localhost:8000/docs
```

---

## Docker

Build

```bash
docker build -t heart-disease-api .
```

Run

```bash
docker run -p 8000:8000 heart-disease-api
```

---

## Example Request

```json
{
  "Age":55,
  "Sex":"M",
  "ChestPainType":"ASY",
  "RestingBP":140,
  "Cholesterol":240,
  "FastingBS":1,
  "RestingECG":"Normal",
  "MaxHR":120,
  "ExerciseAngina":"Y",
  "Oldpeak":2.3,
  "ST_Slope":"Flat"
}
```

Example Response

```json
{
    "prediction":1,
    "probability":0.9374
}
```

---

## Future Improvements

- Unit Testing
- CI/CD using GitHub Actions
- Cloud Deployment
- Model Monitoring
- Explainability using SHAP

---

## Author

Pratik