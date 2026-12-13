# CareerLens: AI-Powered Education & Career Intelligence Platform

Buildathon 2026, Problem Statement 01. One web app covering all seven areas:

| Area | Module | Technique |
|---|---|---|
| AI Admission Assistant | Admissions | TF-IDF cosine retrieval over an FAQ knowledge base |
| Smart Student Management | Students | CRUD records, saved in the browser, live risk status |
| Student Performance Prediction | Performance | Logistic regression trained in `ml/train_model.py` |
| AI Resume Analyzer | Resume | Rule-based scoring and skill extraction |
| Career Recommendation Engine | Careers | Weighted skill-coverage matching across 8 roles |
| Personalized Learning Path Generator | Learning path | Skill-gap phases with week estimates |
| AI Interview Preparation Assistant | Interview | Role-based questions with answer feedback |

## Run
```
npm install
npm start
```
Open http://localhost:3000. No build step and no API keys needed.

## Retrain the model
```
cd ml
pip install -r ../requirements.txt
python train_model.py
```
This rewrites `model.json` and `students_synthetic.csv`. Copy the coefficients into the `M` object in `index.html`.

## Notes
- The student dataset is synthetic. No real student data is used.
- Admission answers use sample institute data.
- Configuration: `.env.example` is a placeholder for a future LLM backend.
