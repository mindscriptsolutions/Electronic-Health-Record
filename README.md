# HealthPredict AI — Multi-Disease Risk Prediction System

An AI-powered clinical decision support web application that predicts risk for 5 diseases simultaneously using Random Forest ML, with Explainable AI (XAI), personalized recommendations, AI chatbot, and clinical PDF reports.

---

## Overview

HealthPredict AI allows users to input basic health metrics and instantly receive risk predictions for Heart Disease, Diabetes, Chronic Kidney Disease, Liver Disease, and Stroke. Each prediction is backed by models trained on real clinical datasets, with feature-level explanations showing exactly which health factors are driving the risk.

---

## Features

- **5 Disease Predictions** — Heart, Diabetes, Kidney, Liver, Stroke
- **Explainable AI (XAI)** — Feature importance × deviation scoring per disease
- **AI Health Chatbot** — GPT-3.5-turbo powered Q&A about results (with rule-based fallback)
- **Overall Health Score** — Composite 0–100 score derived from all 5 risk values
- **Personalized Recommendations** — Diet, exercise, lifestyle, and preventive care per disease
- **Clinical PDF Report** — Downloadable report with assessment ID, predictions, and AI explanation
- **CSV Export** — Full prediction history export
- **Shareable Report Link** — Public assessment URL for sharing with doctors
- **Prediction History** — Trend charts and risk comparison across assessments
- **Secure Auth** — Flask-Login + Bcrypt password hashing

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, Flask |
| ML | scikit-learn (Random Forest), imbalanced-learn (SMOTE) |
| Database | SQLite via Flask-SQLAlchemy |
| Auth | Flask-Login, Flask-Bcrypt |
| AI Chatbot | OpenAI GPT-3.5-turbo |
| PDF Generation | ReportLab |
| Frontend | Bootstrap 5.3, Chart.js, Font Awesome 6 |
| Fonts | Google Fonts — Inter, Space Grotesk |

---

## Datasets

| Disease | Dataset | Source | Samples |
|---|---|---|---|
| Heart Disease | Cleveland Heart Disease | UCI ML Repository | 303 |
| Diabetes | Pima Indians Diabetes | Kaggle / UCI | 768 |
| Kidney Disease | Chronic Kidney Disease (ARFF) | UCI ML Repository | 400 |
| Liver Disease | Indian Liver Patient Records | Kaggle | 583 |
| Stroke | Healthcare Stroke Prediction | Kaggle | 5,110 |

---

## ML Pipeline

Each disease model follows the same pipeline:

```
Raw Dataset → Feature Mapping → Train/Test Split (80/20, stratified)
→ SMOTE Oversampling → StandardScaler → RandomForestClassifier (200 trees)
→ Serialized as .pkl
```

**Input Features (9 unified):**
`age, gender, bmi, blood_pressure, glucose, cholesterol, smoking, alcohol, physical_activity`

**Model Config:**
- `n_estimators = 200`
- `class_weight = 'balanced'`
- `random_state = 42`
- `n_jobs = -1`

---

## XAI — Explainability Method

Risk score per feature is computed as:

```
impact_i = feature_importance_i × ((x_i - ref_i) / max(|ref_i|, 1.0)) × 100
```

Where `ref` is the healthy reference baseline:
`[age=40, gender=0.5, bmi=22, bp=80, glucose=90, cholesterol=150, smoking=0, alcohol=0, activity=1]`

Top 4 factors by absolute impact are shown per disease with directional arrows (▲ risk-increasing / ▼ risk-reducing).

---

## Overall Health Score

```
health_score = 100 - mean(risk_heart, risk_diabetes, risk_kidney, risk_liver, risk_stroke)
```

| Score | Status |
|---|---|
| ≥ 70 | Good |
| 50 – 69 | Moderate Risk |
| < 50 | High Risk |

---

## Project Structure

```
Electronic health record/
├── app.py                  # Flask routes & application entry point
├── predictor.py            # ML inference, XAI scoring, recommendations
├── chatbot.py              # GPT-3.5 chatbot + rule-based fallback
├── database.py             # SQLAlchemy models (User, Prediction)
├── pdf_report.py           # ReportLab PDF generation
├── models/
│   ├── train_models.py     # Model training script
│   ├── heart_model.pkl
│   ├── diabetes_model.pkl
│   ├── kidney_model.pkl
│   ├── liver_model.pkl
│   └── stroke_model.pkl
├── dataset/
│   ├── heart disease/
│   ├── diabetes/
│   ├── chronic+kidney+disease/
│   ├── liver-patient-records/
│   └── Stroke Prediction Dataset/
├── templates/              # Jinja2 HTML templates
├── static/
│   ├── css/style.css
│   └── js/main.js
├── instance/ehr.db         # SQLite database
└── .env                    # API keys and config
```

---

## Setup & Run

**1. Install dependencies**
```bash
pip install flask flask-sqlalchemy flask-login flask-bcrypt python-dotenv
pip install scikit-learn imbalanced-learn numpy pandas scipy
pip install openai reportlab
```

**2. Configure `.env`**
```
SECRET_KEY=your-secret-key
OPENAI_API_KEY=your-openai-key
DATABASE_URL=sqlite:///ehr.db
```

**3. Train models**
```bash
python models/train_models.py
```

**4. Run the app**
```bash
python app.py
```

Visit `http://localhost:5000`

---

## API Endpoints

| Method | Route | Description |
|---|---|---|
| GET | `/` | Landing page |
| GET/POST | `/register` | User registration |
| GET/POST | `/login` | User login |
| GET | `/dashboard` | Assessment form + recent history |
| POST | `/predict` | Run ML prediction |
| POST | `/chat` | AI chatbot (session-based) |
| POST | `/chat/<aid>` | AI chatbot (assessment-based) |
| GET | `/report/pdf` | Download PDF (latest) |
| GET | `/report/pdf/<id>` | Download PDF (by assessment ID) |
| GET | `/report/csv` | Export full history as CSV |
| GET | `/report/share/<id>` | Public shareable report |
| GET | `/assessment/<id>` | Assessment detail view |
| GET | `/history` | Full prediction history + trend chart |

---

## Database Schema

**User** — `id, username, email, password`

**Prediction** — `id, assessment_id, user_id, timestamp, age, gender, bmi, blood_pressure, glucose, cholesterol, smoking, alcohol, physical_activity, heart_risk, diabetes_risk, kidney_risk, liver_risk, stroke_risk, ai_explanation`

Assessment IDs are auto-generated in format: `HRA{YEAR}{COUNT:04d}` (e.g. `HRA20260021`)

---

## Limitations

- BMI, cholesterol, smoking, and alcohol are not present in all training datasets — population-level constants are used as proxies for those diseases
- Pima diabetes dataset is all-female, so gender has no effect on diabetes predictions
- Not a substitute for professional medical diagnosis

---

## License

For academic and research use only. Not intended for clinical deployment without further validation.
