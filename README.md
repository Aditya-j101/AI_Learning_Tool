Learning Intelligence – Early Risk and Completion Prediction

This repository contains a small AI service that reviews learner activity data and produces performance indicators for instructors or program administrators. The intention is to surface early warning signals rather than build a research-grade model. The system looks at how much time a learner spends on content, how they perform on assessments, and how consistently they progress through chapters. Based on these patterns, the service estimates whether a learner is on track to finish a course, flags those whose behavior resembles early dropout, and highlights chapters where participants tend to struggle.

The tool is built as an executable FastAPI application, which means it can be invoked programmatically—no notebooks, no interactive experimentation. The model is trained offline, stored as a serialized artifact, and then loaded into the API for inference.

Core Capabilities

The service currently supports four concrete outputs:

Completion prediction – a binary classification model estimates whether a student is likely to complete a course.

Early-risk identification – learners with low completion probability are flagged so mentors can intervene.

Chapter-level difficulty signals – chapters with unusual combinations of low score, high time requirement, and dropout are surfaced.

Human-readable summaries – the API returns short statements so the output is usable for non-technical staff.

This satisfies the requirement of converting raw learner telemetry into actionable insights.

High-Level Architecture

The codebase is structured along the boundaries that most deployment teams expect:

Data ingestion and validation through FastAPI request models.

Preprocessing for basic data cleaning and type control.

Feature engineering at the student level (aggregated engagement metrics) and at the chapter level (cohort behavior metrics).

Offline training using a small logistic regression pipeline, saved as a model file.

Inference inside the API without retraining.

Simple reporting logic that translates probability outputs into risk signals.

Repository Layout

app/
  main.py
  schemas.py
  preprocessing/
  features/
  inference/
  insights/
  models/
  data/
training/
tests/
requirements.txt
README.md

Each directory has a single responsibility and can be modified or replaced without disrupting the API interface.

Running the Service

Clone the repository and navigate into it.

Create a Python environment and install dependencies:

python -m venv venv
venv\Scripts\activate    (Windows)
pip install -r requirements.txt


Start the API:

uvicorn app.main:app --reload


Open the automatic API explorer:

http://127.0.0.1:8000/docs


From there, calls can be made to the /analyze endpoint.

Input Format

The API expects a list of chapter-level activity records. A minimal example:

{
  "records": [
    {
      "student_id": "S1",
      "course_id": "C101",
      "chapter_order": 1,
      "time_spent": 30,
      "score": 85,
      "completed": 0
    }
  ]
}


Each entry represents a learner interacting with one chapter.

Output Illustration

Typical output contains a list of high-risk students, a list of flagged chapters, and a short verbal summary. A representative example might resemble:

{
  "high_risk_students": ["S12"],
  "difficult_chapters": [3],
  "summary": "One learner may require attention. Chapter 3 shows signals that suggest participants are struggling."
}


The actual values depend on the data submitted.

Model Design

The model is deliberately simple: a logistic regression classifier wrapped in a scaling pipeline. It uses aggregated engagement features rather than raw clicks. The model is trained once on sample data inside the training/ directory and stored in app/models/ as a serialized file. The API simply loads the pipeline and runs prediction on demand.

This approach keeps prediction reproducible and avoids the risk of silent retraining.

AI Usage Notes

Some assistance tools were used during development for code lookup and architectural comparison. All preprocessing steps, feature decisions, model choices, threshold selection, testing, and validation were implemented and verified manually. The final logic reflects intentional decisions rather than generated boilerplate.

Testing

A small pytest suite is included to confirm that:

preprocessing returns a DataFrame

feature engineering produces expected aggregates

inference adds prediction fields

Tests can be executed with:

pytest -q


The objective is confidence in the pipeline, not formal model evaluation.

Ethical Considerations

The dataset is synthetic and extremely small. No real learner data was used. The predictions are not suitable for academic decision-making. Risk thresholds are arbitrary and should be tuned against meaningful cohorts. Chapter diagnostics reflect behavior in toy samples rather than evidence-backed pedagogy.

Known Limitations

Small training set and weak statistical validity

No hyperparameter optimization

Risk thresholds selected heuristically

Difficulty scoring based on simple comparative signals

No persistence or history tracking

These limitations are expected for an internship-scale prototype.

Potential Extensions

If continued, the next logical steps would be:

Incorporating richer behavioral telemetry (sessions, retries, pauses)

Evaluating multiple models or ensembles

Tracking model drift

Providing instructor-level dashboards

Saving assessment runs for comparison

Closing Remarks

This project is intentionally lightweight. The emphasis is on building a usable AI pipeline, exposing the model through an interface, and structuring the code so that additional logic can be introduced later. The core principles—offline training, reproducible inference, and feature-based analysis—are set up in a way that mirrors real deployment patterns on a small scale.
