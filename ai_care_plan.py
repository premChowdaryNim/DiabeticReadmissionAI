from anthropic import Anthropic
from dotenv import load_dotenv
import os

load_dotenv()

client = Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

def generate_ai_care_plan(
    risk_score,
    age,
    time_in_hospital,
    num_medications,
    number_inpatient
):

    if risk_score >= 0.67:
        risk_level = "HIGH"
    elif risk_score >= 0.33:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    prompt = f"""
You are a senior diabetes care coordinator.

Patient Information:
- Risk Level: {risk_level}
- Risk Score: {risk_score:.2%}
- Age Group: {age}
- Hospital Stay: {time_in_hospital} days
- Number of Medications: {num_medications}
- Previous Inpatient Visits: {number_inpatient}

Generate:

1. Risk Summary
2. Follow-Up Recommendations
3. Medication Guidance
4. Lifestyle Recommendations
5. Warning Signs
6. Care Coordination Actions

Use markdown.
Use bullet points.
Keep it concise.
"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1000,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.content[0].text