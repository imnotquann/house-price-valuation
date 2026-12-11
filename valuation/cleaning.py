"""Module 3: cleaning. Every step appends to a log that ends up in the notebook."""
import re

import numpy as np
import pandas as pd

from .config import PROPERTY_TYPE
from .synthetic import PROPERTY_TYPE_TYPED_AS

# Columns where a blank means "the house does not have one" (see data_description)
ABSENT_MEANS_NONE = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "PoolQC", "Fence", "MiscFeature",
]
# Exterior2nd spells three materials differently from Exterior1st
EXTERIOR_FIX = {"Wd Shng": "WdShing", "CmentBd": "CemntBd", "Brk Cmn": "BrkComm"}

# columns whose plausible range is known; used by the cleaning and by the tests
MAX_LOCAL_KM = 15
DISTANCE_COLS = ["dist_school_km", "dist_hospital_km", "dist_university_km",
                 "dist_downtown_km", "dist_park_km", "dist_transit_km"]


class Log:
    def __init__(self):
        self.rows = []

    def add(self, source, field, issue, count, action, reason):
        self.rows.append(dict(source=source, field=field, issue=issue, rows=int(count),
                              action=action, reason=reason))

    def frame(self):
        return pd.DataFrame(self.rows)


def _key(label):
    return re.sub(r"[^a-z0-9]", "", str(label).lower())


def property_type_lookup():
    table = {}
    for code, name in PROPERTY_TYPE.items():
        for variant in [code, name, *PROPERTY_TYPE_TYPED_AS[name]]:
            table[_key(variant)] = name
    return table


def parse_dates(s):
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    us = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
    return iso.fillna(us)


def clean_context(ctx, kaggle, log):
    df = ctx.copy()
    src = "listing feed"

    # dates first, everything else depends on them
    n_us = df["list_date"].str.contains("/").sum()
    for c in ("list_date", "sale_date"):
        df[c] = parse_dates(df[c])
    if df[["list_date", "sale_date"]].isna().any().any():
        raise ValueError("unparsed dates in listing feed")
    log.add(src, "list_date, sale_date", "two date formats", n_us, "parsed to ISO",
            "two agencies export MM/DD/YYYY")

    lookup = property_type_lookup()
    fixed = df["property_type"].map(lambda x: lookup.get(_key(x)))
    if fixed.isna().any():
        raise ValueError(f"unknown property types: {df.loc[fixed.isna(), 'property_type'].unique()}")
    log.add(src, "property_type", f"{df['property_type'].nunique()} spellings of 5 types",
            (fixed != df["property_type"]).sum(), "mapped to canonical label",
            "free-text field filled in by agents")
    df["property_type"] = fixed

    n = len(df)
    df = df.drop_duplicates()
    log.add(src, "row", "exact duplicate", n - len(df), "dropped", "same upload twice")
    n = len(df)
    df = df.sort_values("listing_id").drop_duplicates(["Id", "sale_date"], keep="first")
    log.add(src, "row", "same home reposted", n - len(df), "kept first listing id",
            "a home can only close once on a given date")

    m = df["dist_school_km"] > MAX_LOCAL_KM
    df.loc[m, "dist_school_km"] = (df.loc[m, "dist_school_km"] / 1000).round(2)
    log.add(src, "dist_school_km", f"> {MAX_LOCAL_KM} km inside a 12 km wide city", m.sum(),
            "divided by 1000", "values match metres")

    m = df["days_on_market"] < 0
    df.loc[m, "days_on_market"] *= -1
    log.add(src, "days_on_market", "negative", m.sum(), "sign flipped",
            "start and end typed in the wrong order")

    m = df["renovation_year"] > df["sale_date"].dt.year + 1
    df.loc[m, "renovation_year"] -= 100
    log.add(src, "renovation_year", "after the sale", m.sum(), "minus 100 years",
            "century typo; corrected value equals YearRemodAdd")

    area = df["Id"].map(kaggle.set_index("Id")["GrLivArea"])
    m = df["renovation_cost_usd"] / area > 300  # USD per sq ft, above new construction cost
    df.loc[m, "renovation_cost_usd"] /= 100
    log.add(src, "renovation_cost_usd", "more than building a new house", m.sum(),
            "divided by 100", "cents typed as dollars")
    df["renovation_cost_known"] = df["renovation_cost_usd"].notna().astype(int)
    df["renovation_cost_usd"] = df["renovation_cost_usd"].fillna(0.0)

    hood = df["Id"].map(kaggle.set_index("Id")["Neighborhood"])
    for c in ["latitude", "longitude", *DISTANCE_COLS]:
        k = df[c].isna().sum()
        if k:
            df[c] = df[c].fillna(df.groupby(hood)[c].transform("median"))
            log.add(src, c, "missing", k, "neighbourhood median", "location varies little inside one")
    m = df["days_on_market"].isna()
    # the closing lag is random, so DOM is estimated from list-to-sale time minus a typical lag
    est = (df["sale_date"] - df["list_date"]).dt.days - 37
    df.loc[m, "days_on_market"] = est[m].clip(lower=2)
    log.add(src, "days_on_market", "missing", m.sum(), "sale date - list date - 37",
            "37 days is the average contract-to-closing lag")
    df["days_on_market"] = df["days_on_market"].astype(int)
    df["contractor"] = df["contractor"].fillna("Unknown")
    df["renovation_year"] = df["renovation_year"].astype("Int64")
    return df


def clean_kaggle(kaggle, log):
    df = kaggle.copy()
    src = "Kaggle"

    n = len(df)
    df = df.drop_duplicates(subset=df.columns.difference(["Id"]))
    log.add(src, "row", "duplicate", n - len(df), "dropped", "check only")

    # half-recorded basements: a few homes have a basement but one blank grade
    for c, has in [("BsmtExposure", df["BsmtQual"].notna()), ("BsmtFinType2", df["BsmtFinSF2"] > 0)]:
        m = df[c].isna() & has
        if c == "BsmtExposure":
            df.loc[m, c] = "No"
        else:
            df.loc[m, c] = "Unf"
        log.add(src, c, "blank although basement exists", m.sum(), "most common grade", "isolated omission")

    for c in ABSENT_MEANS_NONE:
        k = df[c].isna().sum()
        df[c] = df[c].fillna("None")
        log.add(src, c, "missing", k, "set to 'None'", "blank means the house has none")

    k = df["LotFrontage"].isna().sum()
    by_hood = df.groupby("Neighborhood")["LotFrontage"].transform("median")
    df["LotFrontage"] = df["LotFrontage"].fillna(by_hood).fillna(df["LotFrontage"].median())
    log.add(src, "LotFrontage", "missing", k, "neighbourhood median", "lots in one subdivision are alike")

    k = df["GarageYrBlt"].isna().sum()
    df["GarageYrBlt"] = df["GarageYrBlt"].fillna(df["YearBuilt"])
    log.add(src, "GarageYrBlt", "missing", k, "YearBuilt", "no garage; placeholder only, not a model input")

    k = df["Electrical"].isna().sum()
    df["Electrical"] = df["Electrical"].fillna("SBrkr")
    log.add(src, "Electrical", "missing", k, "mode", "one home, 91 % share the mode")

    k = df["MasVnrArea"].isna().sum()
    df["MasVnrArea"] = df["MasVnrArea"].fillna(0)
    df["MasVnrType"] = df["MasVnrType"].fillna("None")
    log.add(src, "MasVnrType, MasVnrArea", "missing", k, "None / 0", "other 'None' homes have area 0")
    m = (df["MasVnrType"] == "None") & (df["MasVnrArea"].between(1, 10))
    df.loc[m, "MasVnrArea"] = 0
    log.add(src, "MasVnrArea", "1 sq ft of 'None' veneer", m.sum(), "set to 0", "typing artefact")
    m = (df["MasVnrType"] == "None") & (df["MasVnrArea"] > 10)
    df.loc[m, "MasVnrType"] = "BrkFace"
    log.add(src, "MasVnrType", "area recorded but type 'None'", m.sum(), "set to BrkFace", "most common veneer")
    m = (df["MasVnrType"] != "None") & (df["MasVnrArea"] == 0)
    df.loc[m, "MasVnrType"] = "None"
    log.add(src, "MasVnrType", "type recorded but area 0", m.sum(), "set to None", "no veneer to describe")

    m = df["Exterior2nd"].isin(EXTERIOR_FIX)
    df["Exterior2nd"] = df["Exterior2nd"].replace(EXTERIOR_FIX)
    log.add(src, "Exterior2nd", "spelled differently from Exterior1st", m.sum(), "harmonised", "same material, two codes")
    m = df["MSZoning"] == "C (all)"
    df["MSZoning"] = df["MSZoning"].replace({"C (all)": "C"})
    log.add(src, "MSZoning", "label 'C (all)'", m.sum(), "renamed C", "consistent zoning codes")

    m = df["YearRemodAdd"] > df["YrSold"]
    df.loc[m, "YearRemodAdd"] = df.loc[m, "YrSold"]
    log.add(src, "YearRemodAdd", "after the sale", m.sum(), "capped at YrSold", "negative age otherwise")
    return df


def flag_outliers(df, log):
    """Implausible rows are flagged, not deleted: the flag keeps them out of training only."""
    # De Cock (2011), who compiled the data, advises removing the >4000 sq ft homes.
    # Only the two that also sold far below the line are wrong; the other two fit the trend.
    log_rate = np.log(df["SalePrice"] / df["GrLivArea"])
    z = (log_rate - log_rate.median()) / (1.4826 * (log_rate - log_rate.median()).abs().median())
    df["is_outlier"] = (df["GrLivArea"] > 4000) & (z < -3)
    log.add("merged", "GrLivArea, SalePrice", "> 4000 sq ft sold > 3 robust SD below normal USD/sq ft",
            df["is_outlier"].sum(), "flagged, excluded from training",
            "unfinished 'Partial' sales; price does not describe the finished house")
    return df


def clean_all(kaggle, ctx, macro):
    log = Log()
    homes = clean_kaggle(kaggle, log)
    feed = clean_context(ctx, kaggle, log)
    df = homes.merge(feed, on="Id", how="inner", validate="one_to_one")
    if len(df) != len(homes):
        raise ValueError("some Kaggle sales have no listing record")
    # rates are read in the month of sale, i.e. the valuation date
    df["month"] = df["sale_date"].dt.strftime("%Y-%m")
    df = df.merge(macro, on="month", how="left", validate="many_to_one")
    df = flag_outliers(df, log)
    return df.sort_values(["sale_date", "Id"]).reset_index(drop=True), log.frame()
