import pandas as pd
from app.inference.predict import predict_completion

def test_predict_completion():
    student_df = pd.DataFrame([
        {"student_id": "S1", "avg_score": 70, "total_time_spent": 50, "chapters_attempted": 2, "avg_time_per_chapter": 25}
    ])

    result = predict_completion(student_df)
    assert "completion_prediction" in result.columns
    assert "completion_probability" in result.columns
