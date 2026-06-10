def generate_care_plan(
    risk_score,
    risk_tier
):

    if risk_tier == "HIGH":

        return """
HIGH RISK CARE PLAN

1. Follow-up within 7 days

2. Endocrinologist referral

3. Medication reconciliation

4. Daily glucose monitoring

5. Emergency review if symptoms worsen
"""

    elif risk_tier == "MEDIUM":

        return """
MEDIUM RISK CARE PLAN

1. Follow-up within 14 days

2. Medication review

3. Weekly glucose monitoring

4. Diet consultation
"""

    else:

        return """
LOW RISK CARE PLAN

1. Routine follow-up

2. Continue medication

3. Lifestyle maintenance
"""