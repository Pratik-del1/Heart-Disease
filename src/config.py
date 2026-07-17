from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "Dataset" / "heart.csv"

MODEL_PATH = BASE_DIR / "models" / "heart_pipeline.pkl"

RANDOM_STATE = 42

TARGET = "HeartDisease"