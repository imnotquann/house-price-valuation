"""Module 1: data dictionary (Excel + Markdown). Observed ranges are read from the data."""
import sys
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from valuation.config import ROOT
from valuation.data import load_clean, load_macro
from valuation.features import SELECTED, build_features

DOCS = ROOT / "docs"

# column, type, unit, valid range, how it is generated, business assumption, used in the price model
SYNTHETIC = [
    ("listing_id", "string", "-", "AMS + 6 digits, unique", "Random permutation of 100000-101459.", "Platform's own key; carries no information.", "no"),
    ("property_type", "category", "-", "Single Family, Two-Family, Duplex, Townhouse End, Townhouse Inner", "Mapped from Kaggle BldgType; 30 % of rows are then re-typed with spelling variants.", "Agents fill this in as free text.", "yes"),
    ("listing_agent", "string", "-", "45 names", "Faker name(); one of 45 agents drawn at random.", "Fictional people.", "no"),
    ("agency", "string", "-", "8 names", "Faker last_name() + Realty.", "Two agencies export US-style dates.", "no"),
    ("list_date", "date", "YYYY-MM-DD", "2004-12 to 2010-07", "sale_date - days_on_market - closing lag, lag uniform 28-45 days.", "Contract to closing takes 4-6 weeks.", "no"),
    ("sale_date", "date", "YYYY-MM-DD", "2006-01 to 2010-07", "Random weekday inside Kaggle MoSold / YrSold.", "Closings happen Monday to Friday.", "split only"),
    ("days_on_market", "integer", "days", "2 to 365", "Log-normal, median about 52 days: + winter season, + mortgage rate, + unemployment, + unusual size for the neighbourhood, + poor condition, + unfinished home; noise sd 0.55.", "Homes sell faster in May-July and when money is cheap; odd or worn homes wait longer.", "no (unknown before the sale)"),
    ("latitude", "float", "degrees", "41.95 to 42.10", "Neighbourhood centre + normal jitter (sd 0.15-0.60 km by neighbourhood size, capped at 2.5 sd).", "Centres are hand-set approximations of the real map.", "through distances"),
    ("longitude", "float", "degrees", "-93.75 to -93.55", "As latitude, scaled by cos(latitude).", "As latitude.", "through distances"),
    ("dist_school_km", "float", "km", "0.05 to 15", "Great-circle distance to the nearest of 7 schools x detour factor uniform 1.2-1.4.", "Road distance is 20-40 % longer than a straight line.", "through amenity_score"),
    ("dist_hospital_km", "float", "km", "0.05 to 15", "Same, to the city hospital.", "One hospital serves the city.", "through amenity_score"),
    ("dist_university_km", "float", "km", "0.05 to 15", "Same, to the Iowa State campus.", "Campus is the largest employer.", "yes"),
    ("dist_downtown_km", "float", "km", "0.05 to 15", "Same, to Main Street.", "Single historic centre.", "through amenity_score"),
    ("dist_park_km", "float", "km", "0.05 to 15", "Same, to the nearest of 8 parks.", "-", "through amenity_score"),
    ("dist_transit_km", "float", "km", "0.05 to 15", "Same, to the nearest bus stop; stops every 400 m on five corridors.", "Corridors approximate the city bus network.", "through amenity_score"),
    ("renovation_type", "category", "-", "Not renovated, Kitchen, Bathroom, Basement, Exterior, Full", "Renovated if YearRemodAdd - YearBuilt >= 2. Type drawn with weights that depend on kitchen grade, finished basement and age at remodel.", "Remodel within a year of construction is the builder finishing. 1950 is a floor code in the source, so those homes count as renovated with probability 0.4.", "as renovated flag"),
    ("renovation_year", "integer", "year", "1950 to sale year, blank if none", "Equal to Kaggle YearRemodAdd.", "-", "as years_since_remodel"),
    ("renovation_cost_usd", "float", "USD, nominal", "0 (none or unknown) to 150,000", "Rate per m2 by job type x share of the house x living area x 1.03^(year-2010) x log-normal noise (sd 0.30). Recorded with probability rising from 0 to 1 around 1985.", "Cost depends on the job and the size of the home, never on the sale price. 3 % construction inflation.", "no"),
    ("renovation_cost_known", "integer", "0/1", "0 or 1", "1 if a cost was recorded (added in cleaning).", "Old permits were not digitised.", "no"),
    ("permit_count", "integer", "count", "0 to 7", "Poisson(0.015 x age, age capped at 60), max 6, + 1 if renovated.", "Older homes have collected more permits.", "no"),
    ("contractor", "string", "-", "40 names or 'Unknown'", "Faker company() when a permit was recorded.", "Fictional firms.", "no"),
    ("mortgage_rate_pct", "float", "% a year", "4 to 7.5", "Yearly anchors (5.9, 6.4, 6.3, 6.0, 5.0, 4.7 for 2005-2010) interpolated monthly + AR(1) noise sd 0.15.", "Anchors rounded from the US 30-year mortgage rate. National, the same for every home in a month.", "no (see notebook 04)"),
    ("price_index", "float", "index, Jan 2006 = 100", "90 to 110", "Yearly growth anchors (4, 2, 0.5, -2, -1.5, 0.5 %) compounded monthly + AR(1) noise sd 0.25.", "Ames saw a mild dip in 2008-09, not a crash.", "no"),
    ("unemployment_pct", "float", "%", "2 to 6", "Yearly anchors (3.2, 2.8, 2.8, 3.1, 4.5, 4.6) + AR(1) noise sd 0.12.", "University town, below the national rate.", "no"),
]

DERIVED = [
    ("living_area_m2", "m2", "GrLivArea x 0.0929"), ("basement_area_m2", "m2", "TotalBsmtSF x 0.0929"),
    ("finished_basement_m2", "m2", "(BsmtFinSF1 + BsmtFinSF2) x 0.0929"), ("total_area_m2", "m2", "living + basement area"),
    ("lot_area_m2", "m2", "LotArea x 0.0929"), ("garage_cars", "cars", "GarageCars"),
    ("porch_area_m2", "m2", "deck + all porch types"), ("bathrooms", "count", "full baths + 0.5 x half baths, basement included"),
    ("bedrooms", "count", "BedroomAbvGr"), ("fireplaces", "count", "Fireplaces"),
    ("overall_quality", "1-10", "OverallQual"), ("overall_condition", "1-10", "OverallCond"),
    ("kitchen_quality", "0-5", "KitchenQual: Po 1, Fa 2, TA 3, Gd 4, Ex 5"), ("exterior_quality", "0-5", "ExterQual, same scale"),
    ("basement_exposure", "0-4", "BsmtExposure: none 0 to good 4"), ("heating_quality", "0-5", "HeatingQC, same scale as kitchen"),
    ("central_air", "0/1", "CentralAir = Y"), ("fully_functional", "0/1", "Functional = Typ"),
    ("property_age", "years", "YrSold - YearBuilt"), ("years_since_remodel", "years", "YrSold - YearRemodAdd"),
    ("new_build", "0/1", "property_age <= 1"), ("renovated", "0/1", "renovation_type is not 'Not renovated'"),
    ("amenity_score", "0-100", "Weighted sum of 0.5^(distance / half-distance): transit .25 (0.5 km), school .25 (1 km), downtown .20 (2.5 km), park .15 (0.8 km), university .10 (2 km), hospital .05 (3 km)"),
    ("dist_university_km", "km", "synthetic, see first sheet"), ("neighborhood", "category", "Neighborhood, 25 levels"),
    ("property_type", "category", "synthetic label of BldgType"), ("zoning", "category", "MSZoning"),
    ("surroundings", "category", "Condition1 grouped: normal, busy_road, railway, park"),
]


def observed(s):
    if s.dtype == object or str(s.dtype).startswith("string"):
        return f"{s.nunique()} distinct"
    s = s.dropna()
    if pd.api.types.is_datetime64_any_dtype(s):
        return f"{s.min():%Y-%m-%d} to {s.max():%Y-%m-%d}"
    return f"{s.min():g} to {s.max():g}"


def main():
    sales, macro = load_clean(), load_macro()
    F = build_features(sales)[SELECTED]
    assert [d[0] for d in DERIVED] == [*SELECTED] or set(d[0] for d in DERIVED) == set(SELECTED)

    syn = pd.DataFrame(SYNTHETIC, columns=["column", "type", "unit", "valid range", "generation logic",
                                           "business assumption", "used in price model"])
    syn.insert(4, "observed", [observed(macro[c] if c in macro else sales[c]) for c in syn["column"]])
    feat = pd.DataFrame(DERIVED, columns=["feature", "unit", "definition"])
    feat["observed"] = [observed(F[c]) for c in feat["feature"]]
    missing = set(sales.columns) - set(syn["column"])
    kaggle_cols = pd.DataFrame({"column": [c for c in sales if c in missing and c not in ("month", "is_outlier")]})
    kaggle_cols["type"] = [str(sales[c].dtype) for c in kaggle_cols["column"]]
    kaggle_cols["observed (after cleaning)"] = [observed(sales[c]) for c in kaggle_cols["column"]]

    DOCS.mkdir(exist_ok=True)
    with pd.ExcelWriter(DOCS / "data_dictionary.xlsx", engine="openpyxl") as xl:
        for name, t in {"Synthetic fields": syn, "Model features": feat, "Kaggle fields": kaggle_cols}.items():
            t.to_excel(xl, sheet_name=name, index=False)
            ws = xl.sheets[name]
            ws.freeze_panes = "B2"
            for cell in ws[1]:
                cell.font, cell.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E5F")
            for col in ws.columns:
                longest = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(longest + 2, 12), 55)
                for c in col:
                    c.alignment = Alignment(wrap_text=True, vertical="top")

    md = ["# Data dictionary", "",
          "Base data: Kaggle *House Prices: Advanced Regression Techniques* (column meanings in Kaggle's `data_description.txt`). "
          "Everything below is either simulated by `valuation/synthetic.py` (seed 2026) or derived in `valuation/features.py`.", "",
          "The generator never reads `SalePrice`.", "", "## Synthetic fields", "", syn.to_markdown(index=False), "",
          "## Model features", "", feat.to_markdown(index=False), ""]
    (DOCS / "data_dictionary.md").write_text("\n".join(md))
    print(f"{len(syn)} synthetic fields, {len(feat)} model features")


if __name__ == "__main__":
    main()
