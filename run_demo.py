import pandas as pd

from predict import predict_patient

from care_plan_generator import (
    generate_care_plan
)

sample_patient = {
    "race": 0,
    "gender": 1,
    "age": 7,
    "admission_type_id": 1,
    "discharge_disposition_id": 1,
    "admission_source_id": 1,
    "time_in_hospital": 10,
    "num_lab_procedures": 50,
    "num_procedures": 2,
    "num_medications": 20,
    "number_outpatient": 1,
    "number_emergency": 0,
    "number_inpatient": 5,
    "diag_1": 100,
    "diag_2": 100,
    "diag_3": 100,
    "number_diagnoses": 8,
    "max_glu_serum": 0,
    "A1Cresult": 0,
    "insulin": 1,
    "change": 1,
    "diabetesMed": 1
}

patient = pd.DataFrame(
    [sample_patient]
)

result = predict_patient(patient)

print(result)

print(
    generate_care_plan(
        result["risk_score"],
        result["risk_tier"]
    )
)