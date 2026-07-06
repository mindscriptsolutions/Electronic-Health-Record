import os, csv, io
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session, make_response
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from flask_bcrypt import Bcrypt
from dotenv import load_dotenv
from database import db, User, Prediction, generate_assessment_id
from datetime import datetime, timezone
from predictor import load_models, predict_all, get_recommendations, compute_health_score
from chatbot import explain_results
from pdf_report import generate_pdf

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret')
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL', 'sqlite:///ehr.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

with app.app_context():
    db.create_all()
    load_models()

# ── Auth ──────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = bcrypt.generate_password_hash(request.form['password']).decode('utf-8')
        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
            return redirect(url_for('register'))
        db.session.add(User(username=username, email=email, password=password))
        db.session.commit()
        flash('Account created! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        user = User.query.filter_by(email=request.form['email']).first()
        if user and bcrypt.check_password_hash(user.password, request.form['password']):
            login_user(user)
            return redirect(url_for('dashboard'))
        flash('Invalid credentials.', 'danger')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

# ── Dashboard & Prediction ────────────────────────────────────────────────────

@app.route('/dashboard')
@login_required
def dashboard():
    history = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.timestamp.desc()).limit(5).all()
    return render_template('dashboard.html', history=history)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    f = request.form
    features = [
        float(f['age']), int(f['gender']), float(f['bmi']),
        float(f['blood_pressure']), float(f['glucose']), float(f['cholesterol']),
        int(f['smoking']), int(f['alcohol']), int(f['physical_activity'])
    ]

    predictions = predict_all(features)
    recommendations = get_recommendations(predictions)
    health_score = compute_health_score(predictions)
    assessment_id = generate_assessment_id()

    patient_data = {
        'age': features[0], 'gender': 'Male' if features[1] == 1 else 'Female',
        'bmi': features[2], 'bp': features[3], 'glucose': features[4],
        'cholesterol': features[5], 'smoking': features[6], 'alcohol': features[7]
    }
    explanation = explain_results(predictions, patient_data=patient_data)

    now_local = datetime.now()
    pred = Prediction(
        assessment_id=assessment_id,
        user_id=current_user.id,
        age=features[0], gender=patient_data['gender'],
        bmi=features[2], blood_pressure=features[3], glucose=features[4],
        cholesterol=features[5], smoking=features[6], alcohol=features[7],
        physical_activity=features[8],
        heart_risk=predictions['heart']['risk'],
        diabetes_risk=predictions['diabetes']['risk'],
        kidney_risk=predictions['kidney']['risk'],
        liver_risk=predictions['liver']['risk'],
        stroke_risk=predictions['stroke']['risk'],
        timestamp=now_local,
        ai_explanation=explanation
    )
    db.session.add(pred)
    db.session.commit()

    session['last_predictions'] = predictions
    session['last_patient_data'] = patient_data
    session['last_explanation'] = explanation
    session['last_assessment_id'] = assessment_id
    session['last_timestamp'] = now_local.strftime('%d-%b-%Y %I:%M %p')

    return render_template('results.html',
        predictions=predictions,
        recommendations=recommendations,
        explanation=explanation,
        health_score=health_score,
        patient_data=patient_data,
        assessment_id=assessment_id,
        timestamp=pred.timestamp.strftime('%d-%b-%Y %I:%M %p')
    )

# ── Chatbot API ───────────────────────────────────────────────────────────────

@app.route('/chat', methods=['POST'])
@login_required
def chat():
    data = request.get_json()
    predictions = session.get('last_predictions', {})
    patient_data = session.get('last_patient_data', {})
    reply = explain_results(predictions, patient_data=patient_data, user_message=data.get('message', ''))
    return jsonify({'reply': reply})

@app.route('/chat/<aid>', methods=['POST'])
@login_required
def chat_by_assessment(aid):
    pred = Prediction.query.filter_by(assessment_id=aid, user_id=current_user.id).first_or_404()
    features = [
        pred.age, 1 if pred.gender == 'Male' else 0, pred.bmi,
        pred.blood_pressure, pred.glucose, pred.cholesterol,
        pred.smoking, pred.alcohol, pred.physical_activity
    ]
    try:
        predictions = predict_all(features)
    except Exception:
        predictions = {d: {'risk': getattr(pred, f'{d}_risk'), 'confidence': 0, 'factors': []} for d in ['heart','diabetes','kidney','liver','stroke']}
    patient_data = {
        'age': pred.age, 'gender': pred.gender, 'bmi': pred.bmi,
        'bp': pred.blood_pressure, 'glucose': pred.glucose,
        'cholesterol': pred.cholesterol, 'smoking': pred.smoking, 'alcohol': pred.alcohol
    }
    data = request.get_json()
    reply = explain_results(predictions, patient_data=patient_data, user_message=data.get('message', ''))
    return jsonify({'reply': reply})

# ── PDF Report ────────────────────────────────────────────────────────────────

@app.route('/report/pdf')
@login_required
def download_pdf():
    predictions = session.get('last_predictions', {})
    patient_data = session.get('last_patient_data', {})
    explanation = session.get('last_explanation', '')
    assessment_id = session.get('last_assessment_id', 'N/A')
    timestamp = session.get('last_timestamp', 'N/A')
    recommendations = get_recommendations(predictions)
    health_score = compute_health_score(predictions)

    pdf_bytes = generate_pdf(
        username=current_user.username,
        patient_data=patient_data,
        predictions=predictions,
        health_score=health_score,
        recommendations=recommendations,
        explanation=explanation,
        assessment_id=assessment_id,
        timestamp=timestamp
    )
    response = make_response(pdf_bytes)
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = f'attachment; filename={assessment_id}_report.pdf'
    return response

# ── PDF by Assessment ID (from history) ─────────────────────────────────

@app.route('/report/pdf/<assessment_id>')
@login_required
def download_pdf_by_id(assessment_id):
    pred = Prediction.query.filter_by(
        assessment_id=assessment_id, user_id=current_user.id
    ).first_or_404()
    features = [
        pred.age, 1 if pred.gender == 'Male' else 0, pred.bmi,
        pred.blood_pressure, pred.glucose, pred.cholesterol,
        pred.smoking, pred.alcohol, pred.physical_activity
    ]
    try:
        predictions = predict_all(features)
    except Exception:
        predictions = {
            d: {'risk': getattr(pred, f'{d}_risk'), 'confidence': 0, 'factors': []}
            for d in ['heart', 'diabetes', 'kidney', 'liver', 'stroke']
        }
    patient_data = {
        'age': pred.age, 'gender': pred.gender, 'bmi': pred.bmi,
        'bp': pred.blood_pressure, 'glucose': pred.glucose,
        'cholesterol': pred.cholesterol, 'smoking': pred.smoking, 'alcohol': pred.alcohol
    }
    recommendations = get_recommendations(predictions)
    health_score = compute_health_score(predictions)
    explanation = explain_results(predictions, patient_data=patient_data)
    timestamp = pred.timestamp.strftime('%d-%b-%Y %I:%M %p')

    pdf_bytes = generate_pdf(
        username=current_user.username,
        patient_data=patient_data,
        predictions=predictions,
        health_score=health_score,
        recommendations=recommendations,
        explanation=explanation,
        assessment_id=assessment_id,
        timestamp=timestamp
    )
    response = make_response(pdf_bytes)
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = f'attachment; filename={assessment_id}_report.pdf'
    return response

# ── CSV Export ────────────────────────────────────────────────────────────────────────────────────

@app.route('/report/csv')
@login_required
def download_csv():
    records = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.timestamp.desc()).all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Assessment ID', 'Date', 'Age', 'Gender', 'BMI', 'Blood Pressure',
                     'Glucose', 'Cholesterol', 'Smoking', 'Alcohol', 'Physical Activity',
                     'Heart Risk%', 'Diabetes Risk%', 'Kidney Risk%', 'Liver Risk%', 'Stroke Risk%'])
    for r in records:
        writer.writerow([
            r.assessment_id, r.timestamp.strftime('%d-%b-%Y'),
            r.age, r.gender, r.bmi, r.blood_pressure, r.glucose, r.cholesterol,
            'Yes' if r.smoking else 'No', 'Yes' if r.alcohol else 'No',
            'Yes' if r.physical_activity else 'No',
            r.heart_risk, r.diabetes_risk, r.kidney_risk, r.liver_risk, r.stroke_risk
        ])
    response = make_response(output.getvalue())
    response.headers['Content-Type'] = 'text/csv'
    response.headers['Content-Disposition'] = f'attachment; filename={current_user.username}_health_history.csv'
    return response

# ── Share Report (shareable link) ────────────────────────────────────────────

@app.route('/report/share/<assessment_id>')
def share_report(assessment_id):
    pred = Prediction.query.filter_by(assessment_id=assessment_id).first_or_404()
    return render_template('share.html', pred=pred, assessment_id=assessment_id)

# ── Assessment Detail ─────────────────────────────────────────────────────────

@app.route('/assessment/<assessment_id>')
@login_required
def assessment_detail(assessment_id):
    pred = Prediction.query.filter_by(
        assessment_id=assessment_id, user_id=current_user.id
    ).first_or_404()

    # Rebuild predictions dict from stored values
    predictions = {
        'heart':    {'risk': pred.heart_risk,    'confidence': 0, 'factors': []},
        'diabetes': {'risk': pred.diabetes_risk, 'confidence': 0, 'factors': []},
        'kidney':   {'risk': pred.kidney_risk,   'confidence': 0, 'factors': []},
        'liver':    {'risk': pred.liver_risk,    'confidence': 0, 'factors': []},
        'stroke':   {'risk': pred.stroke_risk,   'confidence': 0, 'factors': []},
    }
    # Re-run model to get confidence + factors
    features = [
        pred.age, 1 if pred.gender == 'Male' else 0, pred.bmi,
        pred.blood_pressure, pred.glucose, pred.cholesterol,
        pred.smoking, pred.alcohol, pred.physical_activity
    ]
    try:
        predictions = predict_all(features)
    except Exception:
        pass

    patient_data = {
        'age': pred.age, 'gender': pred.gender, 'bmi': pred.bmi,
        'bp': pred.blood_pressure, 'glucose': pred.glucose,
        'cholesterol': pred.cholesterol, 'smoking': pred.smoking, 'alcohol': pred.alcohol
    }
    recommendations = get_recommendations(predictions)
    health_score = compute_health_score(predictions)
    # Use stored explanation — never regenerate so chat history stays consistent
    explanation = pred.ai_explanation or explain_results(predictions, patient_data=patient_data)

    return render_template('assessment_detail.html',
        pred=pred,
        predictions=predictions,
        recommendations=recommendations,
        health_score=health_score,
        explanation=explanation,
        patient_data=patient_data,
        assessment_id=assessment_id,
        timestamp=pred.timestamp.strftime('%d-%b-%Y %I:%M %p')
    )

# ── History ───────────────────────────────────────────────────────────────────

@app.route('/history')
@login_required
def history():
    records = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.timestamp.desc()).all()
    chart_records = list(reversed(records[:10]))
    chart_labels = [r.timestamp.strftime('%b %d') for r in chart_records]
    chart_data = {
        'heart':    [r.heart_risk for r in chart_records],
        'diabetes': [r.diabetes_risk for r in chart_records],
        'kidney':   [r.kidney_risk for r in chart_records],
        'liver':    [r.liver_risk for r in chart_records],
        'stroke':   [r.stroke_risk for r in chart_records],
    }
    # Per-disease trend arrows (latest vs previous)
    trend = {}
    if len(records) >= 2:
        latest, prev = records[0], records[1]
        for d in ['heart', 'diabetes', 'kidney', 'liver', 'stroke']:
            curr_val = getattr(latest, f'{d}_risk')
            prev_val = getattr(prev, f'{d}_risk')
            diff = round(curr_val - prev_val, 1)
            trend[d] = {'diff': diff, 'arrow': '↓' if diff < 0 else ('↑' if diff > 0 else '→'), 'color': 'success' if diff < 0 else ('danger' if diff > 0 else 'secondary')}
    return render_template('history.html', records=records,
                           chart_labels=chart_labels, chart_data=chart_data, trend=trend)

if __name__ == '__main__':
    app.run(debug=True)
