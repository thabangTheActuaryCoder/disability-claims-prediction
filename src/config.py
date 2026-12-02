"""Project configuration: paths, constants, column definitions."""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "disability_claims.csv"

# ── Reproducibility ───────────────────────────────────────────────────
RANDOM_SEED = 42
TEST_SIZE = 0.20

# ── Target ────────────────────────────────────────────────────────────
TARGET = "Claim_12M"

# ── Columns to drop ──────────────────────────────────────────────────
DROP_COLS = ["Member_ID", "Feature_Run_Date"]

# ── Column groups ─────────────────────────────────────────────────────
NUMERIC_COLS = [
    "Salary",
    "Age",
    "Service_Years",
    "Previous_Sick_Days",
    "Chronic_Condition_Count",
    "Hospital_Admissions_Last3Y",
    "Benefit_Multiple",
    "Employer_Size",
]

LOW_CARD_CAT_COLS = [
    "Industry",
    "Gender",
    "Province",
    "Occupation_Class",
    "Waiting_Period_Days",
    "Smoker",
    "Mental_Health_Flag",
]

HIGH_CARD_CAT_COLS = [
    "Scheme_Code",
]
