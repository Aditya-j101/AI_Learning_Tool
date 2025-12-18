import pandas as pd

def identify_high_risk_students(student_df: pd.DataFrame, threshold: float = 0.75):
    """
    Flag students as high risk based on low completion probability
    """
    high_risk = student_df[
        student_df["completion_probability"]<threshold
        ]["student_id"].tolist()
    
    return high_risk

def identify_difficult_chapters(chapter_df: pd.DataFrame):
    """ Identifies difficult chapters using the dropout rate,
     average score, time spent."""
    
    difficult = []
    avg_score_threshold = chapter_df["avg_score"].quantile(0.4)
    avg_time_threshold = chapter_df["avg_time_spent"].quantile(0.6)
    dropout_threshold = chapter_df["dropout_rate"].quantile(0.6)

    for _,row in chapter_df.iterrows():
        signals = 0
        if row["avg_score"] < avg_score_threshold:
            signals += 1
        if row["avg_time_spent"] > avg_time_threshold:
            signals += 1
        if row["dropout_rate"] > dropout_threshold:
            signals += 1
        
        if signals >= 2:
            difficult.append(int(row["chapter_order"]))
    
    return difficult

def generate_summary(high_risk_students, difficult_chapters):
    """ Generates human readable summary for admins and mentors"""
    summary_parts = []
    if high_risk_students:
        summary_parts.append(
            f"{len(high_risk_students)} students are at risk of not completing the course."
        )
    else:
        summary_parts.append("No High risk stuedents detected at this time")
    if difficult_chapters:
        summary_parts.append(
            f"Chapters {difficult_chapters} may require content or pacing improvements."
        )
    else:
        summary_parts.append("No Significantly difficult chapters detected.")
    return " ".join(summary_parts)