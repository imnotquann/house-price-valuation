"""Project-wide constants. Anything the team may want to tune lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 2026
TARGET = "SalePrice"
SQFT_TO_M2 = 0.092903

# Time split. The model is selected on TRAIN, checked once on TEST, then refitted
# on everything up to TEST_END. Sales after that play the role of live traffic.
TRAIN_END = "2009-06-30"
TEST_END = "2009-12-31"

# KPIs agreed in module 1
KPI = {
    "mape_max": 0.10,          # average error we accept
    "within_10pct_min": 0.65,  # share of homes priced within +/-10 %
    "abs_bias_max": 0.03,      # mean signed % error
    "coverage_90": (0.87, 0.95),
}

# Cost of a wrong estimate, as a fraction of the dollar gap. Gaps inside the
# tolerance are normal negotiation room and cost nothing.
COST = {"tolerance": 0.05, "under": 0.50, "over": 0.30}

# Kaggle BldgType codes and the labels used everywhere else
PROPERTY_TYPE = {
    "1Fam": "Single Family", "2fmCon": "Two-Family", "Duplex": "Duplex",
    "TwnhsE": "Townhouse End", "Twnhs": "Townhouse Inner",
}
