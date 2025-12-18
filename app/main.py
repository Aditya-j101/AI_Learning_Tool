from fastapi import FastAPI
from app.schemas import LearnerDataRequest, InsightResponse
from app.preprocessing.preprocess import preprocess_records
from app.features.feature_engineering import (
    build_student_features,
    build_chapter_features
)
from app.inference.predict import predict_completion
from app.insights.insights import(
    identify_high_risk_students,
    identify_difficult_chapters,
    generate_summary
)

app = FastAPI(title = "Learning Intelligence AI Tool")
@app.get("/")
def health_check():
    return {"status": "AI Tool is running"}

@app.post("/analyze", response_model = InsightResponse)
def analyze_learners(data: LearnerDataRequest):

    df = preprocess_records(data.records)

    student_df = build_student_features(df)
    chapter_df = build_chapter_features(df)

    student_predictions = predict_completion(student_df)

    high_risk_students = identify_high_risk_students(student_predictions)
    difficult_chapters = identify_difficult_chapters(chapter_df)
    summary = generate_summary(high_risk_students, difficult_chapters)

    #Temporary Placeholder Logic

    return InsightResponse(
        high_risk_students=high_risk_students,
        difficult_chapters=difficult_chapters,
        summary=summary
    )