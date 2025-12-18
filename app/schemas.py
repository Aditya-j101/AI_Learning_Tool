from pydantic import BaseModel
from typing import List

class LearnerRecord(BaseModel):
    student_id: str
    course_id: str
    chapter_order: int
    time_spent: float #Minutes
    score: float #0 to 100
    completed: int #1 = completed and 0 = not completed

class LearnerDataRequest(BaseModel):
    records: List[LearnerRecord]

class PredictionResult(BaseModel):
    student_id: str
    completion_prediction: int
    risk_flag: str

class InsightResponse(BaseModel):
    high_risk_students: List[str]
    difficult_chapters: List[int]
    summary: str