import pandas as pd
from app.features.feature_engineering import build_student_features

def test_build_student_features():
    df = pd.DataFrame([
        {"student_id": "S1", "course_id": "C101", "chapter_order": 1, "time_spent": 30, "score": 85, "completed": 0},
        {"student_id": "S1", "course_id": "C101", "chapter_order": 2, "time_spent": 20, "score": 60, "completed": 0}
    ])

    student_df = build_student_features(df)
    assert "avg_score" in student_df.columns
    assert "total_time_spent" in student_df.columns
    assert student_df.iloc[0]["avg_score"] == 72.5