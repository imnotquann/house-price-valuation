"""Module 4: features.

`build_features` is row-wise, so the same function serves training and the API.
Anything that has to be learned from data (encoders, scalers) sits in the sklearn
pipeline and is therefore refitted inside every CV fold.

Left out on purpose:
  price per m2       contains the target; used in EDA only
  days_on_market     only known once the home has sold
  SaleType/Condition describe the transaction, not the home being listed
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from .config import SQFT_TO_M2

GRADE = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
EXPOSURE = {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4}
GARAGE_FINISH = {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3}
BSMT_FINISH = {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}

# weight of each amenity in the proximity score and distance (km) at which it halves
AMENITY_WEIGHT = {
    "dist_transit_km": (0.25, 0.5), "dist_school_km": (0.25, 1.0),
    "dist_downtown_km": (0.20, 2.5), "dist_park_km": (0.15, 0.8),
    "dist_university_km": (0.10, 2.0), "dist_hospital_km": (0.05, 3.0),
}


def amenity_score(df):
    """0-100; each amenity loses half of its points every `half` km."""
    score = sum(w * 0.5 ** (df[c] / half) for c, (w, half) in AMENITY_WEIGHT.items())
    return (100 * score).round(1)


def traffic_exposure(condition1):
    return condition1.map({"Artery": "busy_road", "Feedr": "busy_road",
                           "PosN": "park", "PosA": "park", "Norm": "normal"}).fillna("railway")


def build_features(df):
    m2 = SQFT_TO_M2
    f = pd.DataFrame(index=df.index)

    # size
    f["living_area_m2"] = df["GrLivArea"] * m2
    f["basement_area_m2"] = df["TotalBsmtSF"] * m2
    f["finished_basement_m2"] = (df["BsmtFinSF1"] + df["BsmtFinSF2"]) * m2
    f["total_area_m2"] = f["living_area_m2"] + f["basement_area_m2"]
    f["upper_floor_share"] = df["2ndFlrSF"] / df["GrLivArea"]
    f["lot_area_m2"] = df["LotArea"] * m2
    f["lot_frontage_m"] = df["LotFrontage"] * 0.3048
    f["garage_cars"] = df["GarageCars"]
    f["garage_area_m2"] = df["GarageArea"] * m2
    f["porch_area_m2"] = (df["WoodDeckSF"] + df["OpenPorchSF"] + df["EnclosedPorch"]
                          + df["3SsnPorch"] + df["ScreenPorch"]) * m2
    f["masonry_m2"] = df["MasVnrArea"] * m2
    f["bathrooms"] = (df["FullBath"] + df["BsmtFullBath"]
                      + 0.5 * (df["HalfBath"] + df["BsmtHalfBath"]))
    f["bedrooms"] = df["BedroomAbvGr"]
    f["rooms"] = df["TotRmsAbvGrd"]
    f["fireplaces"] = df["Fireplaces"]

    # quality
    f["overall_quality"] = df["OverallQual"]
    f["overall_condition"] = df["OverallCond"]
    for new, old in [("kitchen_quality", "KitchenQual"), ("exterior_quality", "ExterQual"),
                     ("basement_height", "BsmtQual"), ("heating_quality", "HeatingQC"),
                     ("fireplace_quality", "FireplaceQu")]:
        f[new] = df[old].map(GRADE)
    f["basement_exposure"] = df["BsmtExposure"].map(EXPOSURE)
    f["basement_finish"] = df["BsmtFinType1"].map(BSMT_FINISH)
    f["garage_finish"] = df["GarageFinish"].map(GARAGE_FINISH)
    f["central_air"] = (df["CentralAir"] == "Y").astype(int)
    f["paved_drive"] = (df["PavedDrive"] == "Y").astype(int)
    f["fully_functional"] = (df["Functional"] == "Typ").astype(int)
    f["quality_x_area"] = df["OverallQual"] * f["total_area_m2"]

    # age and renovation
    f["property_age"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
    f["years_since_remodel"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
    f["new_build"] = (f["property_age"] <= 1).astype(int)
    f["renovated"] = (df["renovation_type"] != "Not renovated").astype(int)
    f["renovation_cost_per_m2"] = df["renovation_cost_usd"] / f["living_area_m2"]
    f["permit_count"] = df["permit_count"]

    # location and market
    for c in AMENITY_WEIGHT:
        f[c] = df[c]
    f["amenity_score"] = amenity_score(df)
    f["mortgage_rate_pct"] = df["mortgage_rate_pct"]
    f["price_index"] = df["price_index"]
    f["unemployment_pct"] = df["unemployment_pct"]

    # categories
    f["neighborhood"] = df["Neighborhood"]
    f["property_type"] = df["property_type"]
    f["zoning"] = df["MSZoning"]
    f["house_style"] = df["HouseStyle"]
    f["foundation"] = df["Foundation"]
    f["exterior"] = df["Exterior1st"]
    f["garage_type"] = df["GarageType"]
    f["surroundings"] = traffic_exposure(df["Condition1"])
    return f


CATEGORICAL = ["neighborhood", "property_type", "zoning", "house_style", "foundation",
               "exterior", "garage_type", "surroundings"]
# long right tails; log1p is applied for the linear models only (trees do not care)
SKEWED = ["living_area_m2", "basement_area_m2", "finished_basement_m2", "total_area_m2",
          "lot_area_m2", "lot_frontage_m", "porch_area_m2", "masonry_m2", "garage_area_m2",
          "quality_x_area", "renovation_cost_per_m2"]

# Result of the selection in notebook 04: 28 of 53 columns, same CV error as all of them.
SELECTED = [
    "living_area_m2", "basement_area_m2", "finished_basement_m2", "total_area_m2",
    "lot_area_m2", "garage_cars", "porch_area_m2", "bathrooms", "bedrooms", "fireplaces",
    "overall_quality", "overall_condition", "kitchen_quality", "exterior_quality",
    "basement_exposure", "heating_quality", "central_air", "fully_functional",
    "property_age", "years_since_remodel", "new_build", "renovated",
    "amenity_score", "dist_university_km",
    "neighborhood", "property_type", "zoning", "surroundings",
]


def numeric_columns(columns):
    return [c for c in columns if c not in CATEGORICAL]


class Log1pColumns(BaseEstimator, TransformerMixin):
    """log1p on the listed columns, everything else untouched."""

    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            if c in X:
                X[c] = np.log1p(X[c])
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def linear_preprocessor(columns):
    cat = [c for c in columns if c in CATEGORICAL]
    num = numeric_columns(columns)
    return Pipeline([
        ("log", Log1pColumns([c for c in SKEWED if c in num])),
        ("cols", ColumnTransformer([
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                  sparse_output=False), cat),
        ], verbose_feature_names_out=False)),
    ])


def tree_preprocessor(columns, seed=0):
    cat = [c for c in columns if c in CATEGORICAL]
    num = numeric_columns(columns)
    other = [c for c in cat if c != "neighborhood"]
    steps = [("num", "passthrough", num)]
    if "neighborhood" in cat:
        # cross-fitted inside fit_transform, so a home never sees its own price
        steps.append(("hood", TargetEncoder(target_type="continuous", cv=5, random_state=seed), ["neighborhood"]))
    if other:
        steps.append(("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), other))
    pre = ColumnTransformer(steps, verbose_feature_names_out=False)
    return pre.set_output(transform="pandas")


def vif_table(X):
    """VIF_j = 1 / (1 - R2_j), regressing column j on all the others.

    Done with least squares instead of inverting the correlation matrix, which
    silently gives nonsense when columns are exact sums of each other.
    """
    Z = X.to_numpy(dtype=float)
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    out = {}
    for j, name in enumerate(X.columns):
        rest = np.delete(Z, j, axis=1)
        beta, *_ = np.linalg.lstsq(rest, Z[:, j], rcond=None)
        unexplained = np.mean((Z[:, j] - rest @ beta) ** 2)
        out[name] = np.inf if unexplained < 1e-8 else 1 / unexplained
    return pd.Series(out).sort_values(ascending=False)


def drop_high_vif(X, limit=10.0, protect=()):
    """Drop the worst column one at a time until every VIF is under the limit."""
    cols, dropped = list(X.columns), []
    while True:
        v = vif_table(X[cols])
        v_free = v[~v.index.isin(protect)]
        if v.max() <= limit or v_free.empty or v_free.iloc[0] <= limit:
            return cols, pd.DataFrame(dropped, columns=["feature", "vif_when_dropped"])
        worst = v_free.index[0]
        dropped.append((worst, round(float(v_free.iloc[0]), 1)))
        cols.remove(worst)
