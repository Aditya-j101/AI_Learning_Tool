import pandas as pd
from app.preprocessing.preprocess import preprocess_records

def test_preprocess_records():
    records = [
        {
            "student_id": "S1",
            "course_id": "C101",
            "chapter_order": 1,
            "time_spent": 30,
            "score": 85,
            "completed": 0
        }
    ]
    
    df = preprocess_records(records)
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 1
    assert "student_id" in df.columns