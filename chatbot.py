import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

SYSTEM_PROMPT = """You are a knowledgeable, empathetic AI health assistant integrated into a clinical decision support system.
You have the patient's exact health measurements and disease risk scores.

Rules:
- Always reference the patient's ACTUAL numbers (e.g. "Your blood pressure of 145 mmHg is above the normal range of 120 mmHg")
- Explain the biological/medical reason WHY that number increases a specific disease risk
- Give 2-3 concrete, actionable steps the patient can take
- End with a reminder to consult a doctor
- Write in a warm, clear tone — like a knowledgeable friend, not a robot
- Never use bullet points in chat replies — write in flowing paragraphs
- Keep replies to 4-6 sentences"""

def build_context(predictions: dict, patient_data: dict) -> str:
    risk_lines = "\n".join(
        f"  - {d.capitalize()}: {v['risk']}% risk (model confidence: {v['confidence']}%)"
        for d, v in predictions.items() if v
    )
    pd = patient_data
    return f"""Patient Health Profile:
  Age: {pd.get('age')} | BMI: {pd.get('bmi')} | Blood Pressure: {pd.get('bp')} mmHg
  Glucose: {pd.get('glucose')} mg/dL | Cholesterol: {pd.get('cholesterol')} mg/dL
  Smoking: {'Yes' if pd.get('smoking') else 'No'} | Alcohol: {'Yes' if pd.get('alcohol') else 'No'}

Disease Risk Predictions:
{risk_lines}

Normal reference ranges: BP < 120 mmHg, Glucose 70-99 mg/dL (fasting), Cholesterol < 200 mg/dL, BMI 18.5-24.9"""

def explain_results(predictions: dict, patient_data: dict = None, user_message: str = None) -> str:
    context = build_context(predictions, patient_data or {})
    if user_message:
        prompt = f"{context}\n\nPatient's question: {user_message}"
    else:
        prompt = f"{context}\n\nPlease give a clear, personalized summary of these results and the most important next steps."

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            max_tokens=350,
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return _fallback_explanation(predictions, patient_data, user_message)

def _fallback_explanation(predictions: dict, patient_data: dict = None, user_message: str = None) -> str:
    pd = patient_data or {}
    bp = pd.get('bp', 0)
    glucose = pd.get('glucose', 0)
    chol = pd.get('cholesterol', 0)
    bmi = pd.get('bmi', 0)

    high = [(d, v['risk']) for d, v in predictions.items() if v and v['risk'] >= 60]
    moderate = [(d, v['risk']) for d, v in predictions.items() if v and 30 <= v['risk'] < 60]

    parts = []

    if user_message:
        # Try to give a specific answer based on keywords
        msg_lower = user_message.lower()
        for disease, risk in (high + moderate):
            if disease in msg_lower or 'why' in msg_lower:
                reasons = []
                if bp > 120: reasons.append(f"your blood pressure ({bp} mmHg) is above the normal range of 120 mmHg")
                if glucose > 99: reasons.append(f"your glucose level ({glucose} mg/dL) exceeds the healthy fasting range of 70-99 mg/dL")
                if chol > 200: reasons.append(f"your cholesterol ({chol} mg/dL) is above the recommended 200 mg/dL")
                if bmi > 24.9: reasons.append(f"your BMI ({bmi}) is above the healthy range of 18.5-24.9")
                if reasons:
                    parts.append(f"Your {disease} disease risk of {risk}% is elevated primarily because {', and '.join(reasons)}.")
                    parts.append(f"These factors are known to increase {disease} disease risk over time.")
                    parts.append("Addressing these through diet, exercise, and regular monitoring can significantly reduce your risk.")
                break

    if not parts:
        if high:
            d, r = high[0]
            parts.append(f"Your {d} disease risk is HIGH at {r}%, which requires prompt attention.")
        if moderate:
            d, r = moderate[0]
            parts.append(f"Your {d} disease risk is at a moderate level ({r}%), indicating early warning signs.")
        if not high and not moderate:
            parts.append("Your overall disease risk levels are within a healthy range — great work maintaining your health!")

    parts.append("Please consult a qualified healthcare provider for a proper medical evaluation and personalized treatment plan.")
    return " ".join(parts)
