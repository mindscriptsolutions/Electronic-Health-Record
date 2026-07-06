import pickle, os
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
DISEASES = ['heart', 'diabetes', 'kidney', 'liver', 'stroke']
FEATURE_NAMES = ['Age', 'Gender', 'BMI', 'Blood Pressure', 'Glucose', 'Cholesterol', 'Smoking', 'Alcohol', 'Physical Activity']
# Healthy reference ranges for directional impact
HEALTHY_REF = [40, 0.5, 22.0, 80.0, 90.0, 150.0, 0, 0, 1]

_models = {}

def load_models():
    for d in DISEASES:
        path = os.path.join(MODEL_DIR, f'{d}_model.pkl')
        if os.path.exists(path):
            with open(path, 'rb') as f:
                _models[d] = pickle.load(f)

def predict_all(features: list) -> dict:
    """Returns risk%, confidence%, and top contributing factors per disease."""
    X = np.array(features).reshape(1, -1)
    results = {}
    for d in DISEASES:
        if d not in _models:
            continue
        pipeline = _models[d]
        clf = pipeline.named_steps['clf']
        scaler = pipeline.named_steps['scaler']
        X_scaled = scaler.transform(X)

        proba = clf.predict_proba(X_scaled)[0]
        risk = round(proba[1] * 100, 1)
        confidence = round(max(proba) * 100, 1)

        # Feature importance x deviation from healthy reference = directional impact
        importances = clf.feature_importances_
        ref = np.array(HEALTHY_REF)
        # Use absolute scale deviation, capped to avoid binary feature inflation
        scale = np.maximum(np.abs(ref), 1.0)
        deviation = (X[0] - ref) / scale
        raw_impact = importances * deviation * 100  # signed impact score

        top_indices = np.argsort(np.abs(raw_impact))[::-1][:4]
        factors = [
            {'name': FEATURE_NAMES[i], 'impact': round(float(raw_impact[i]), 1)}
            for i in top_indices
        ]
        results[d] = {'risk': risk, 'confidence': confidence, 'factors': factors}
    return results

def compute_health_score(predictions: dict) -> dict:
    """Overall health score 0-100 (higher = healthier)."""
    risks = [v['risk'] for v in predictions.values() if v]
    avg_risk = sum(risks) / len(risks) if risks else 0
    score = round(100 - avg_risk, 1)
    if score >= 70:
        status = 'Good'
    elif score >= 50:
        status = 'Moderate Risk'
    else:
        status = 'High Risk'
    return {'score': score, 'status': status}


RECOMMENDATIONS = {
    'heart': {
        'diet': ['Reduce saturated fats and sodium', 'Eat more fruits, vegetables, and whole grains', 'Include omega-3 rich foods (salmon, walnuts)'],
        'exercise': ['30 min moderate cardio 5x/week', 'Avoid high-intensity exercise without medical clearance'],
        'lifestyle': ['Quit smoking', 'Limit alcohol', 'Monitor blood pressure regularly'],
        'preventive': ['Annual lipid panel', 'ECG screening', 'Consult cardiologist if risk > 60%']
    },
    'diabetes': {
        'diet': ['Limit refined carbs and sugary drinks', 'Choose low glycemic index foods', 'Eat smaller, frequent meals'],
        'exercise': ['150 min/week of moderate aerobic activity', 'Include resistance training 2x/week'],
        'lifestyle': ['Maintain healthy weight', 'Monitor blood glucose regularly', 'Reduce stress'],
        'preventive': ['Annual HbA1c test', 'Fasting glucose check', 'Consult endocrinologist if risk > 60%']
    },
    'kidney': {
        'diet': ['Reduce sodium and protein intake', 'Stay well hydrated (2L water/day)', 'Limit potassium-rich foods if advised'],
        'exercise': ['Low-impact activities: walking, swimming', 'Avoid dehydration during exercise'],
        'lifestyle': ['Control blood pressure and diabetes', 'Avoid NSAIDs and nephrotoxic drugs'],
        'preventive': ['Annual kidney function tests (creatinine, eGFR)', 'Urine protein test', 'Consult nephrologist if risk > 60%']
    },
    'liver': {
        'diet': ['Avoid alcohol completely', 'Reduce fatty and processed foods', 'Eat antioxidant-rich foods (berries, leafy greens)'],
        'exercise': ['Regular moderate exercise to reduce fatty liver', '30 min walk daily'],
        'lifestyle': ['Avoid hepatotoxic medications', 'Maintain healthy BMI', 'Get vaccinated for Hepatitis A & B'],
        'preventive': ['Annual liver function tests (ALT, AST)', 'Ultrasound screening', 'Consult hepatologist if risk > 60%']
    },
    'stroke': {
        'diet': ['DASH or Mediterranean diet', 'Reduce sodium to < 2300mg/day', 'Increase potassium intake'],
        'exercise': ['Regular aerobic exercise', 'Avoid prolonged sitting'],
        'lifestyle': ['Control hypertension strictly', 'Quit smoking', 'Manage atrial fibrillation if present'],
        'preventive': ['Regular blood pressure monitoring', 'Cholesterol screening', 'Consult neurologist if risk > 60%']
    }
}

def get_recommendations(predictions: dict) -> dict:
    recs = {}
    for disease, data in predictions.items():
        if data and data['risk'] >= 30:
            recs[disease] = {
                'risk': data['risk'],
                'level': 'High' if data['risk'] >= 60 else 'Moderate',
                **RECOMMENDATIONS[disease]
            }
    return recs
