import joblib
import pandas as pd
import os

MODEL_PATH = "app/models/completion_model.pkl"

#Load model once at startup
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Trained model not found. Please run training script first")

completion_model = joblib.load(MODEL_PATH)

def predict_completion(student_features: pd.DataFrame) -> pd.DataFrame:
    """
    Runs course completion prediction on student level features.
    """
    feature_cols = [
        "avg_score",
        "total_time_spent",
        "chapters_attempted",
        "avg_time_per_chapter",
    ]

    X = student_features[feature_cols]
    predictions = completion_model.predict(X)
    probabilities = completion_model.predict_proba(X)[:, 1]

    student_features["completion_prediction"] = predictions
    student_features["completion_probability"] = probabilities

    return student_features

