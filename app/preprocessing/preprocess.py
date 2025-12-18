import pandas as pd

def preprocess_records(records):
    """
    Converts incoming learner records into a clean DataFrame
    suitable for feature engineering and model inference.
    """

    rows = []
    for r in records:
        # Support both dicts and Pydantic models
        if hasattr(r, "dict"):
            rows.append(r.dict())
        else:
            rows.append(r)

    data = pd.DataFrame(rows)

    # Basic sanity checks
    data = data.dropna(subset=["student_id", "course_id"])

    # Fill missing numerical values with safe defaults
    if "time_spent" in data.columns:
        data["time_spent"] = data["time_spent"].fillna(data["time_spent"].median())

    if "score" in data.columns:
        data["score"] = data["score"].fillna(0)

    data["chapter_order"] = data["chapter_order"].astype(int)
    data["completed"] = data["completed"].astype(int)

    return data
