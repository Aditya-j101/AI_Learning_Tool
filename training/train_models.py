import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import os

#Load Sample training data
DATA_PATH = "app/data/sample_input.csv"
df = pd.read_csv(DATA_PATH)

#Aggregate to student level

student_df = (
    df.groupby("student_id")
    .agg(
        avg_score = ("score", "mean"),
        total_time_spent = ("time_spent", "sum"),
        chapters_attempted = ("chapter_order", "nunique"),
        completed = ("completed", "max")
    )
    .reset_index()
)

student_df["avg_time_per_chapter"] = (student_df["total_time_spent"] / student_df["chapters_attempted"])

#Features and Target
X = student_df[
    ["avg_score", "total_time_spent", "chapters_attempted", "avg_time_per_chapter"]
]

y = student_df["completed"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

#Pipeline for scaling + model
model_pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("model", LogisticRegression())
    ]
)
#train the model
model_pipeline.fit(X_train, y_train)
os.makedirs("app/models", exist_ok=True)

joblib.dump(model_pipeline, "app/models/completion_model.pkl")
print("Completion prediction model trained and saved successfully")