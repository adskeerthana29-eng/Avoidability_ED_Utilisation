# ============================================================
# UC07 — NAVIGATION SERVICE
# ============================================================
#
# Flow:
#
# Patient
#    ↓
# CatBoost prediction
#    ↓
# Navigation rules
#    ↓
# Final navigation result
# ============================================================

from pathlib import Path
import sys


# ============================================================
# 1. PROJECT PATH
# ============================================================

BASE_DIR = Path(
    __file__
).resolve().parents[2]


# ============================================================
# 2. PREDICTION SERVICE PATH
# ============================================================

PREDICTION_DIR = (
    BASE_DIR
    / "ml"
    / "prediction"
)


sys.path.insert(
    0,
    str(PREDICTION_DIR)
)


# ============================================================
# 3. IMPORT PREDICTION
# ============================================================

from prediction_service import (
    predict_patient
)


# ============================================================
# 4. IMPORT NAVIGATION RULES
# ============================================================

from navigation_rules import (
    generate_navigation
)


# ============================================================
# 5. MAIN NAVIGATION FUNCTION
# ============================================================

def navigate_patient(patient):

    # --------------------------------------------------------
    # Step 1
    # Get CatBoost prediction
    # --------------------------------------------------------

    prediction_result = predict_patient(
        patient
    )


    # --------------------------------------------------------
    # Step 2
    # Apply navigation rules
    # --------------------------------------------------------

    navigation_result = generate_navigation(

        patient,

        prediction_result
    )


    # --------------------------------------------------------
    # Step 3
    # Return complete result
    # --------------------------------------------------------

    return navigation_result