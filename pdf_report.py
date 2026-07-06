from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.enums import TA_CENTER
from io import BytesIO
from datetime import datetime

def generate_pdf(username, patient_data, predictions, health_score, recommendations, explanation, assessment_id='N/A', timestamp='N/A'):
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=1.5*cm, bottomMargin=1.5*cm,
                            leftMargin=2*cm, rightMargin=2*cm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('title', parent=styles['Title'], fontSize=20, textColor=colors.HexColor('#0d6efd'), spaceAfter=4)
    h2 = ParagraphStyle('h2', parent=styles['Heading2'], fontSize=13, textColor=colors.HexColor('#0d6efd'), spaceBefore=12, spaceAfter=4)
    normal = styles['Normal']
    center = ParagraphStyle('center', parent=normal, alignment=TA_CENTER)

    story = []

    # Header
    story.append(Paragraph("HealthPredict AI", title_style))
    story.append(Paragraph("Personalized Health Risk Report", center))
    story.append(Paragraph(f"Patient: <b>{username}</b> &nbsp;&nbsp; Assessment ID: <b>{assessment_id}</b> &nbsp;&nbsp; Generated: <b>{timestamp}</b>", center))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#0d6efd'), spaceAfter=10))

    # Health Score
    score_color = '#198754' if health_score['score'] >= 70 else ('#ffc107' if health_score['score'] >= 50 else '#dc3545')
    story.append(Paragraph("Overall Health Score", h2))
    score_data = [[
        Paragraph(f"<font size=28 color='{score_color}'><b>{health_score['score']}</b></font> / 100", center),
        Paragraph(f"Status: <b>{health_score['status']}</b>", normal)
    ]]
    story.append(Table(score_data, colWidths=[8*cm, 9*cm]))
    story.append(Spacer(1, 0.3*cm))

    # Patient Parameters
    story.append(Paragraph("Health Parameters", h2))
    params = [
        ['Parameter', 'Value'],
        ['Age', str(int(patient_data.get('age', '-')))],
        ['BMI', str(patient_data.get('bmi', '-'))],
        ['Blood Pressure', f"{patient_data.get('bp', '-')} mmHg"],
        ['Glucose', f"{patient_data.get('glucose', '-')} mg/dL"],
        ['Cholesterol', f"{patient_data.get('cholesterol', '-')} mg/dL"],
        ['Smoking', 'Yes' if patient_data.get('smoking') else 'No'],
        ['Alcohol', 'Yes' if patient_data.get('alcohol') else 'No'],
    ]
    t = Table(params, colWidths=[8*cm, 9*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0d6efd')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8f9fa'), colors.white]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dee2e6')),
        ('PADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t)

    # Disease Predictions
    story.append(Paragraph("Disease Risk Predictions", h2))
    pred_data = [['Disease', 'Risk %', 'Confidence %', 'Level']]
    for disease, data in predictions.items():
        if data:
            level = 'High' if data['risk'] >= 60 else ('Moderate' if data['risk'] >= 30 else 'Low')
            pred_data.append([disease.capitalize(), f"{data['risk']}%", f"{data['confidence']}%", level])
    t2 = Table(pred_data, colWidths=[5*cm, 4*cm, 4*cm, 4*cm])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0d6efd')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8f9fa'), colors.white]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dee2e6')),
        ('PADDING', (0,0), (-1,-1), 6),
        ('ALIGN', (1,0), (-1,-1), 'CENTER'),
    ]))
    story.append(t2)

    # AI Explanation
    story.append(Paragraph("AI Health Explanation", h2))
    story.append(Paragraph(explanation, normal))

    # Recommendations
    if recommendations:
        story.append(Paragraph("Personalized Recommendations", h2))
        for disease, rec in recommendations.items():
            story.append(Paragraph(f"<b>{disease.capitalize()} ({rec['level']} Risk — {rec['risk']}%)</b>", normal))
            for section, items in [('Diet', rec['diet']), ('Exercise', rec['exercise']),
                                   ('Lifestyle', rec['lifestyle']), ('Preventive', rec['preventive'])]:
                story.append(Paragraph(f"<b>{section}:</b> {' | '.join(items)}", normal))
            story.append(Spacer(1, 0.2*cm))



    doc.build(story)
    return buf.getvalue()
