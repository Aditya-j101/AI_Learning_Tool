import pandas as pd

def build_student_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates learner activity to student level
    for completion and risk prediction"""

    student_features = (
        df.groupby("student_id")
        .agg(
            avg_score = ("score", "mean"),
            total_time_spent = ("time_spent", "sum"),
            chapters_attempted = ("chapter_order", "nunique"),
            completion_status = ("completed", "max")
        )
        .reset_index()
    )

    # Engagement Indicator
    student_features["avg_time_per_chapter"] = ( student_features["total_time_spent"] / student_features["chapters_attempted"] )

    return student_features

def build_chapter_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates learner activity at chapter level
    to identity difficult chapters.
    """
    chapter_features = (
        df.groupby("chapter_order")
        .agg(
            avg_score = ("score", "mean"),
            avg_time_spent = ("time_spent", "mean"),
            dropout_rate = ("completed", lambda x: 1 - x.mean())
        ).reset_index()
    )

    return chapter_features