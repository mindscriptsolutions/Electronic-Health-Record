"""
Train Random Forest models using real datasets for all 5 diseases.
Run: python models/train_models.py
"""
import os, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset')
SAVE_DIR    = os.path.dirname(os.path.abspath(__file__))

# ── Common features used by the app ──────────────────────────────────────────
# [age, gender(0/1), bmi, blood_pressure, glucose, cholesterol, smoking(0/1), alcohol(0/1), physical_activity(0/1)]
APP_FEATURES = ['age', 'gender', 'bmi', 'blood_pressure', 'glucose', 'cholesterol', 'smoking', 'alcohol', 'physical_activity']

def save_model(name, X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    try:
        sm = SMOTE(random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)
    except Exception:
        pass
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1))
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(f"\n[{name.upper()}] AUC: {auc:.3f}")
    print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))
    path = os.path.join(SAVE_DIR, f'{name}_model.pkl')
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved: {path}")

# ── 1. HEART DISEASE ─────────────────────────────────────────────────────────
def train_heart():
    cols = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','target']
    df = pd.read_csv(os.path.join(DATASET_DIR, 'heart disease', 'processed.cleveland.data'),
                     header=None, names=cols, na_values='?')
    df.dropna(inplace=True)
    df['target'] = (df['target'] > 0).astype(int)
    # Map to app features: age, gender(sex), bmi(missing→median), bp(trestbps), glucose(fbs proxy→0/1*120+80), chol, smoking→0, alcohol→0, activity→0
    df['gender']            = df['sex'].astype(int)
    df['bmi']               = 26.0   # Cleveland has no BMI — use population median
    df['blood_pressure']    = df['trestbps']
    df['glucose']           = df['fbs'].apply(lambda x: 130 if x == 1 else 90)  # fbs: >120mg/dL flag
    df['cholesterol']       = df['chol']
    df['smoking']           = 0
    df['alcohol']           = 0
    df['physical_activity'] = df['thalach'].apply(lambda x: 1 if x >= 120 else 0)
    X = df[APP_FEATURES].values
    y = df['target'].values
    save_model('heart', X, y)

# ── 2. DIABETES ──────────────────────────────────────────────────────────────
def train_diabetes():
    df = pd.read_csv(os.path.join(DATASET_DIR, 'diabetes', 'diabetes.csv'))
    # Replace 0s with NaN for physiological columns and fill with median
    for col in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
        df[col] = df[col].replace(0, np.nan)
        df[col].fillna(df[col].median(), inplace=True)
    df['age']               = df['Age']
    df['gender']            = 0   # Pima dataset is all female
    df['bmi']               = df['BMI']
    df['blood_pressure']    = df['BloodPressure']
    df['glucose']           = df['Glucose']
    df['cholesterol']       = 200.0  # not in dataset — use normal reference
    df['smoking']           = 0
    df['alcohol']           = 0
    df['physical_activity'] = df['BMI'].apply(lambda x: 0 if x > 30 else 1)
    X = df[APP_FEATURES].values
    y = df['Outcome'].values
    save_model('diabetes', X, y)

# ── 3. KIDNEY DISEASE ────────────────────────────────────────────────────────
def train_kidney():
    from scipy.io import arff
    # Use full arff which has cleaner encoding
    arff_path = os.path.join(DATASET_DIR, 'chronic+kidney+disease', 'chronic_kidney_disease_full.arff')
    if not os.path.exists(arff_path):
        arff_path = os.path.join(DATASET_DIR, 'chronic+kidney+disease', 'chronic_kidney_disease.arff')
    # Parse manually to avoid scipy whitespace issues
    rows, cols_list = [], []
    in_data = False
    with open(arff_path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line.lower().startswith('@attribute'):
                parts = line.split()
                cols_list.append(parts[1].strip("'"))
            elif line.lower() == '@data':
                in_data = True
            elif in_data and line and not line.startswith('%'):
                rows.append(line.split(','))
    df = pd.DataFrame(rows)
    df.columns = cols_list + [f'extra_{i}' for i in range(len(df.columns) - len(cols_list))] if len(df.columns) > len(cols_list) else cols_list
    df = df[cols_list]  # keep only declared columns
    df.replace(['?', ' ?', '? ', ' ? '], np.nan, inplace=True)
    df = df.apply(lambda c: c.str.strip() if c.dtype == object else c)
    df['class'] = df['class'].map({'ckd': 1, 'notckd': 0})
    df.dropna(subset=['class'], inplace=True)

    df['age']               = pd.to_numeric(df['age'], errors='coerce').fillna(df['age'].mode()[0] if df['age'].mode().size else 45)
    df['blood_pressure']    = pd.to_numeric(df['bp'],  errors='coerce').fillna(80)
    df['glucose']           = pd.to_numeric(df['bgr'], errors='coerce').fillna(120)
    df['gender']            = df['sex'].map({'male':1,'female':0,'Male':1,'Female':0}).fillna(0) if 'sex' in df.columns else 0
    df['bmi']               = 25.0
    df['cholesterol']       = 200.0
    df['smoking']           = 0
    df['alcohol']           = 0
    df['physical_activity'] = df['appet'].map({'good':1,'poor':0}).fillna(0)

    for col in APP_FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col].median() if df[col].dtype != object else 0)

    X = df[APP_FEATURES].values.astype(float)
    y = df['class'].values.astype(int)
    save_model('kidney', X, y)

# ── 4. LIVER DISEASE ─────────────────────────────────────────────────────────
def train_liver():
    df = pd.read_csv(os.path.join(DATASET_DIR, 'liver-patient-records', 'indian_liver_patient.csv'))
    df.dropna(inplace=True)
    df['target'] = (df['Dataset'] == 1).astype(int)
    df['age']               = df['Age']
    df['gender']            = df['Gender'].map({'Male':1,'Female':0})
    df['bmi']               = 25.0   # not in dataset
    df['blood_pressure']    = 80.0   # not in dataset
    df['glucose']           = 100.0  # not in dataset
    df['cholesterol']       = df['Total_Bilirubin'] * 40 + 150  # proxy from bilirubin
    df['smoking']           = 0
    df['alcohol']           = df['Alamine_Aminotransferase'].apply(lambda x: 1 if x > 56 else 0)
    df['physical_activity'] = 0
    X = df[APP_FEATURES].values.astype(float)
    y = df['target'].values
    save_model('liver', X, y)

# ── 5. STROKE ────────────────────────────────────────────────────────────────
def train_stroke():
    df = pd.read_csv(os.path.join(DATASET_DIR, 'Stroke Prediction Dataset', 'healthcare-dataset-stroke-data.csv'))
    df = df[df['gender'] != 'Other']
    df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
    df['bmi'].fillna(df['bmi'].median(), inplace=True)
    df['gender']            = df['gender'].map({'Male':1,'Female':0})
    df['blood_pressure']    = df['hypertension'].apply(lambda x: 140 if x == 1 else 115)
    df['glucose']           = df['avg_glucose_level']
    df['cholesterol']       = 200.0
    df['smoking']           = df['smoking_status'].apply(lambda x: 1 if x in ['smokes','formerly smoked'] else 0)
    df['alcohol']           = 0
    df['physical_activity'] = df['work_type'].apply(lambda x: 0 if x == 'Never_worked' else 1)
    X = df[APP_FEATURES].values.astype(float)
    y = df['stroke'].values.astype(int)
    save_model('stroke', X, y)

# ── Run all ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Training models with real datasets...\n")
    train_heart()
    train_diabetes()
    train_kidney()
    train_liver()
    train_stroke()
    print("\nAll 5 models trained and saved successfully.")
