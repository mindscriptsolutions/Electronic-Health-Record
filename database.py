from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    predictions = db.relationship('Prediction', backref='user', lazy=True)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    assessment_id = db.Column(db.String(20), unique=True, nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    # Input features
    age = db.Column(db.Float)
    gender = db.Column(db.String(10))
    bmi = db.Column(db.Float)
    blood_pressure = db.Column(db.Float)
    glucose = db.Column(db.Float)
    cholesterol = db.Column(db.Float)
    smoking = db.Column(db.Integer)
    alcohol = db.Column(db.Integer)
    physical_activity = db.Column(db.Integer)
    # Results (probability 0-100)
    heart_risk = db.Column(db.Float)
    diabetes_risk = db.Column(db.Float)
    kidney_risk = db.Column(db.Float)
    liver_risk = db.Column(db.Float)
    stroke_risk = db.Column(db.Float)
    # Stored AI explanation
    ai_explanation = db.Column(db.Text, nullable=True)

def generate_assessment_id():
    """Generates ID like HRA20260021"""
    from datetime import datetime
    year = datetime.utcnow().year
    count = Prediction.query.count() + 1
    return f"HRA{year}{count:04d}"
