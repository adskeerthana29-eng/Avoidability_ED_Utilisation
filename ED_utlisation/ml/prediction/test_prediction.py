from prediction_service import predict_patient


patient = {

    # -------------------------
    # PAST / HISTORICAL
    # -------------------------

    "past_diagnosis_category_mode": "Respiratory",

    "triage_acuity": "Low",

    "prior_ed_visits": 3,

    "ed_visits_last_30_days": 2,

    "ed_visits_last_90_days": 4,

    "days_since_last_ed_visit": 15,

    "care_management_contact_last_90_days": 0,

    "pcp_visits_last_12_months": 0,

    "days_since_last_pcp_visit": 365,


    # -------------------------
    # CURRENT
    # -------------------------

    "age": 45,

    "gender": "Female",

    "region": "Urban",

    "condition": "Cough",

    "diagnosis_category": "Respiratory",

    "severity": "Mild",

    "systolic_bp": 120,

    "diastolic_bp": 80,

    "heart_rate": 78,

    "temperature": 98.4,

    "respiratory_rate": 16,

    "oxygen_saturation": 98,

    "symptom_fever_chills": "No",

    "symptom_cold_cough": "Yes",

    "symptom_vomiting": "No",

    "symptom_duration_days": 3,

    "barrier_no_insurance": 1,

    "barrier_after_hours_problem": 1,

    "transportation_barrier": 1,

    "alternative_care_access": 0,

    "has_primary_care_provider": 0
}


# ============================================================
# PREDICT
# ============================================================

result = predict_patient(patient)


print("\n" + "=" * 60)
print("UC07 PREDICTION")
print("=" * 60)

print(
    "Probability:",
    result["potentially_avoidable_probability"]
)

print(
    "Prediction:",
    result["prediction"]
)

print(
    "Classification:",
    result["classification"]
)