import pandas as pd

def create_age_group(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0, 40, 60, 120],
        labels=["Young", "Older", "Senior"]
    )

    return df

def create_cholesterol_level(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Cholesterol_level"] = pd.cut(
        df["Cholesterol"],
        bins=[-1, 200, 239, float("inf")],
        labels=["Normal", "High", "Very High"]
    )

    return df

def create_chest_pain_risk(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Chest_pain_risk"] = (
        df["ChestPainType"]
        + "_"
        + df["ST_Slope"]
        + df["ExerciseAngina"]
    )

    return df

def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:

    columns = [
        "ChestPainType",
        "ExerciseAngina",
        "ST_Slope",
        "Cholesterol"
    ]

    return df.drop(columns=columns)

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:

    df = create_age_group(df)

    df = create_cholesterol_level(df)

    df = create_chest_pain_risk(df)

    df = drop_unused_columns(df)

    return df