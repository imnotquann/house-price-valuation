"""Turns a listing typed into the API or the app into the raw columns the features need."""
from enum import Enum
from typing import Optional

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from .config import PROPERTY_TYPE, SQFT_TO_M2
from .geography import NEIGHBORHOOD_CENTER, amenity_points, nearest_km

Neighborhood = Enum("Neighborhood", {k: k for k in sorted(NEIGHBORHOOD_CENTER)}, type=str)
PropertyType = Enum("PropertyType", {v.replace(" ", "_").replace("-", "_"): v for v in PROPERTY_TYPE.values()}, type=str)
Surroundings = Enum("Surroundings", {k: k for k in ("normal", "busy_road", "railway", "park")}, type=str)
Zoning = Enum("Zoning", {k: k for k in ("RL", "RM", "FV", "RH", "C")}, type=str)
Grade = Enum("Grade", {k: k for k in ("Poor", "Fair", "Average", "Good", "Excellent")}, type=str)

GRADE_CODE = {"Poor": "Po", "Fair": "Fa", "Average": "TA", "Good": "Gd", "Excellent": "Ex"}
CONDITION_CODE = {"normal": "Norm", "busy_road": "Feedr", "railway": "RRAn", "park": "PosN"}
ROAD_FACTOR = 1.3  # straight line to road distance, centre of the range used in the simulation


class Listing(BaseModel):
    neighborhood: Neighborhood
    living_area_m2: float = Field(gt=20, lt=600, description="above-ground living area")
    year_built: int = Field(ge=1870, le=2010)
    overall_quality: int = Field(5, ge=1, le=10, description="materials and finish, 1-10")
    overall_condition: int = Field(5, ge=1, le=10)
    property_type: PropertyType = PropertyType["Single_Family"]
    valuation_year: int = Field(2010, ge=2006, le=2010)
    year_remodeled: Optional[int] = Field(None, ge=1870, le=2010)
    lot_area_m2: Optional[float] = Field(None, gt=50, lt=25_000, description="blank = neighbourhood median")
    basement_area_m2: float = Field(90, ge=0, lt=400)
    finished_basement_m2: float = Field(40, ge=0, lt=400)
    basement_exposure: int = Field(1, ge=0, le=4, description="0 no basement, 1 none, 2 minimum, 3 average, 4 good")
    bedrooms: int = Field(3, ge=0, le=8)
    bathrooms: float = Field(2, ge=0, le=6, description="half baths count 0.5")
    fireplaces: int = Field(0, ge=0, le=4)
    garage_cars: int = Field(2, ge=0, le=5)
    porch_area_m2: float = Field(10, ge=0, lt=150)
    kitchen_quality: Grade = Grade.Average
    exterior_quality: Grade = Grade.Average
    heating_quality: Grade = Grade.Good
    central_air: bool = True
    fully_functional: bool = Field(True, description="no repairs needed")
    surroundings: Surroundings = Surroundings.normal
    zoning: Optional[Zoning] = None
    latitude: Optional[float] = Field(None, ge=41.95, le=42.10)
    longitude: Optional[float] = Field(None, ge=-93.75, le=-93.55)

    @model_validator(mode="after")
    def check_consistency(self):
        if self.year_built > self.valuation_year:
            raise ValueError("year_built is after valuation_year")
        if self.year_remodeled is not None and not self.year_built <= self.year_remodeled <= self.valuation_year:
            raise ValueError("year_remodeled must lie between year_built and valuation_year")
        if self.finished_basement_m2 > self.basement_area_m2:
            raise ValueError("finished_basement_m2 is larger than basement_area_m2")
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("give both latitude and longitude, or neither")
        return self


def to_raw_row(listing, hood_defaults):
    """One-row frame with the columns `build_features` reads.

    Fields that only feed columns outside SELECTED get a neutral filler.
    """
    hood = listing.neighborhood.value
    typical = hood_defaults.get(hood, {})
    remodeled = listing.year_remodeled or listing.year_built
    basement = listing.basement_area_m2
    lat, lon = listing.latitude, listing.longitude
    if lat is None:
        lat, lon = NEIGHBORHOOD_CENTER[hood][:2]
    full = int(listing.bathrooms)
    row = {
        "GrLivArea": listing.living_area_m2 / SQFT_TO_M2,
        "TotalBsmtSF": basement / SQFT_TO_M2,
        "BsmtFinSF1": listing.finished_basement_m2 / SQFT_TO_M2,
        "LotArea": (listing.lot_area_m2 or typical.get("lot_area_m2", 900.0)) / SQFT_TO_M2,
        "GarageCars": listing.garage_cars,
        "OpenPorchSF": listing.porch_area_m2 / SQFT_TO_M2,
        "FullBath": full, "HalfBath": round(2 * (listing.bathrooms - full)),
        "BedroomAbvGr": listing.bedrooms, "Fireplaces": listing.fireplaces,
        "OverallQual": listing.overall_quality, "OverallCond": listing.overall_condition,
        "KitchenQual": GRADE_CODE[listing.kitchen_quality.value],
        "ExterQual": GRADE_CODE[listing.exterior_quality.value],
        "HeatingQC": GRADE_CODE[listing.heating_quality.value],
        "BsmtExposure": ["None", "No", "Mn", "Av", "Gd"][listing.basement_exposure if basement > 0 else 0],
        "CentralAir": "Y" if listing.central_air else "N",
        "Functional": "Typ" if listing.fully_functional else "Min1",
        "YrSold": listing.valuation_year, "YearBuilt": listing.year_built, "YearRemodAdd": remodeled,
        "renovation_type": "Full" if remodeled - listing.year_built >= 2 else "Not renovated",
        "Neighborhood": hood, "property_type": listing.property_type.value,
        "MSZoning": listing.zoning.value if listing.zoning else typical.get("zoning", "RL"),
        "Condition1": CONDITION_CODE[listing.surroundings.value],
        # fillers, not used by the deployed model
        **dict.fromkeys(["BsmtFinSF2", "2ndFlrSF", "GarageArea", "WoodDeckSF", "EnclosedPorch", "3SsnPorch",
                         "ScreenPorch", "MasVnrArea", "BsmtFullBath", "BsmtHalfBath", "renovation_cost_usd",
                         "permit_count"], 0),
        "LotFrontage": 70, "TotRmsAbvGrd": 6, "BsmtQual": "TA", "FireplaceQu": "None", "BsmtFinType1": "Unf",
        "GarageFinish": "Unf", "PavedDrive": "Y", "HouseStyle": "1Story", "Foundation": "PConc",
        "Exterior1st": "VinylSd", "GarageType": "Attchd",
        "mortgage_rate_pct": 5.0, "price_index": 100.0, "unemployment_pct": 4.5,
    }
    for name, points in amenity_points().items():
        row[f"dist_{name}_km"] = max(float(nearest_km([lat], [lon], points)[0]) * ROAD_FACTOR, 0.05)
    return pd.DataFrame([row])
