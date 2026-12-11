"""Synthetic listing context for the Ames sales.

Rule that everything here follows: the generator never sees SalePrice. If it did,
the model would simply learn our own simulation back. Location comes from the
geography of Ames, renovation from the Kaggle remodel fields, time on market from
season, rates and how unusual the house is.
"""
import numpy as np
import pandas as pd
from faker import Faker

from .config import PROPERTY_TYPE, SEED, SQFT_TO_M2, TARGET
from .geography import NEIGHBORHOOD_CENTER, amenity_points, nearest_km

# Yearly anchors, rounded from US/Iowa conditions of the period. Months in between
# are interpolated with a small autocorrelated wiggle.
MACRO_ANCHORS = {
    # mid-year: (30y mortgage rate %, local price index growth %/yr, unemployment %)
    2005: (5.9, 4.0, 3.2), 2006: (6.4, 2.0, 2.8), 2007: (6.3, 0.5, 2.8),
    2008: (6.0, -2.0, 3.1), 2009: (5.0, -1.5, 4.5), 2010: (4.7, 0.5, 4.6),
}

PROPERTY_TYPE_TYPED_AS = {
    "Single Family": ["single family", "Single-Family", "SFR", "1Fam", "Detached House"],
    "Two-Family": ["2-Family", "two family", "2fmCon"],
    "Duplex": ["duplex", "DUPLEX", "Dplx"],
    "Townhouse End": ["townhouse end", "Twnhs End", "TownhouseE"],
    "Townhouse Inner": ["townhouse inner", "Twnhs Int", "TownhouseI"],
}

# USD per m2 of living area (2010 dollars) and share of the house the job covers
RENOVATION_JOBS = {
    "Kitchen": (1400, 0.10), "Bathroom": (1600, 0.05), "Basement": (450, 0.40),
    "Exterior": (110, 1.00), "Full": (520, 1.00),
}


def _rng(block):
    """Independent stream per block, so editing one block leaves the rest unchanged."""
    return np.random.default_rng([SEED, block])


def macro_monthly():
    rng = _rng(1)
    months = pd.period_range("2005-01", "2010-12", freq="M")
    t = months.year + (months.month - 0.5) / 12
    years = np.array(list(MACRO_ANCHORS)) + 0.5
    rate, growth, unemp = np.array(list(MACRO_ANCHORS.values())).T

    def wiggle(sd, rho=0.8):
        e = rng.normal(0, sd, len(months))
        for i in range(1, len(e)):
            e[i] = rho * e[i - 1] + np.sqrt(1 - rho**2) * e[i]
        return e

    index = 100 * np.cumprod(1 + np.interp(t, years, growth) / 1200)
    index = 100 * index / index[12]  # Jan 2006 = 100
    return pd.DataFrame({
        "month": months.astype(str),
        "mortgage_rate_pct": (np.interp(t, years, rate) + wiggle(0.15)).round(2),
        "price_index": (index + wiggle(0.25)).round(2),
        "unemployment_pct": (np.interp(t, years, unemp) + wiggle(0.12)).round(2),
    })


def location_block(homes):
    rng = _rng(2)
    center = np.array([NEIGHBORHOOD_CENTER[n] for n in homes["Neighborhood"]])
    n = len(homes)
    # cap the jitter at 2.5 sd so nobody ends up in the next town
    dy, dx = np.clip(rng.normal(size=(2, n)), -2.5, 2.5) * center[:, 2]
    lat = center[:, 0] + dy / 111.0
    lon = center[:, 1] + dx / (111.0 * np.cos(np.radians(center[:, 0])))
    out = pd.DataFrame({"latitude": lat.round(5), "longitude": lon.round(5)})
    # straight line -> road distance: US circuity is usually put around 1.2-1.4
    detour = rng.uniform(1.2, 1.4, n)
    for name, points in amenity_points().items():
        out[f"dist_{name}_km"] = np.maximum(nearest_km(lat, lon, points) * detour, 0.05).round(2)
    return out


def renovation_block(homes):
    rng = _rng(3)
    fake = Faker("en_US")
    fake.seed_instance(SEED)
    crews = [fake.company() for _ in range(40)]
    n = len(homes)
    built, remod = homes["YearBuilt"].to_numpy(), homes["YearRemodAdd"].to_numpy()

    # A remodel within a year of construction is just the builder finishing up.
    # 1950 is a floor code in the Ames data ("1950 or earlier"), so for pre-1950
    # homes it only tells us that a remodel may have happened.
    renovated = remod - built >= 2
    floor_code = (remod == 1950) & (built < 1950)
    renovated &= ~(floor_code & (rng.random(n) > 0.4))

    kind = np.full(n, "Not renovated", dtype=object)
    for i in np.flatnonzero(renovated):
        w = {"Kitchen": 0.28, "Bathroom": 0.22, "Basement": 0.15, "Exterior": 0.20, "Full": 0.15}
        if homes["KitchenQual"].iat[i] in ("Gd", "Ex"):
            w["Kitchen"] += 0.20
        if homes["BsmtFinSF1"].iat[i] == 0:
            w["Basement"] = 0.02
        if remod[i] - built[i] > 40:
            w["Full"] += 0.15
        p = np.array(list(w.values()))
        kind[i] = rng.choice(list(w), p=p / p.sum())

    area = homes["GrLivArea"].to_numpy() * SQFT_TO_M2
    cost = np.full(n, np.nan)
    for job, (per_m2, share) in RENOVATION_JOBS.items():
        m = kind == job
        # older jobs were cheaper in nominal terms: ~3 % a year construction inflation
        cost[m] = per_m2 * share * area[m] * 1.03 ** (remod[m] - 2010) * rng.lognormal(0, 0.30, m.sum())

    # electronic permit records start thin and improve; before that cost is unknown
    recorded = rng.random(n) < 1 / (1 + np.exp(-(remod - 1985) / 6))
    cost[~recorded] = np.nan
    age = homes["YrSold"].to_numpy() - built
    permits = np.minimum(rng.poisson(0.015 * np.clip(age, 0, 60)), 6) + renovated
    return pd.DataFrame({
        "renovation_type": kind,
        "renovation_year": pd.array(np.where(renovated, remod, 0), dtype="Int64"),
        "renovation_cost_usd": np.round(cost, -2),
        "permit_count": permits.astype(int),
        "contractor": np.where(renovated & recorded, rng.choice(crews, n), None),
    }).assign(renovation_year=lambda d: d["renovation_year"].mask(d["renovation_year"] == 0))


def market_block(homes, macro):
    rng = _rng(4)
    n = len(homes)
    month_start = pd.to_datetime(dict(year=homes["YrSold"], month=homes["MoSold"], day=1))
    day = (rng.random(n) * month_start.dt.days_in_month).astype(int)
    sale = month_start + pd.to_timedelta(day, unit="D")
    sale -= pd.to_timedelta(np.clip(sale.dt.dayofweek - 4, 0, None), unit="D")  # closings are Mon-Fri
    sale = sale.where(sale >= month_start, sale + pd.Timedelta(days=3))

    m = macro.set_index("month").loc[month_start.dt.strftime("%Y-%m")]
    # Ames peaks May-July; winter listings sit longer
    season = 0.22 * np.cos(2 * np.pi * (homes["MoSold"].to_numpy() - 12.5) / 12)
    log_area = np.log(homes["GrLivArea"])
    g = log_area.groupby(homes["Neighborhood"])
    unusual = ((log_area - g.transform("mean")) / g.transform("std").fillna(0.25)).abs()
    log_dom = (
        np.log(52)
        + season
        + 0.10 * (m["mortgage_rate_pct"].to_numpy() - 5.5)
        + 0.06 * (m["unemployment_pct"].to_numpy() - 3.0)
        + 0.10 * unusual.to_numpy()
        + 0.15 * (homes["OverallCond"].to_numpy() < 5)
        + 0.20 * (homes["SaleCondition"].to_numpy() == "Partial")
        + rng.normal(0, 0.55, n)
    )
    dom = np.clip(np.exp(log_dom), 2, 365).round().astype(int)
    closing = rng.integers(28, 46, n)  # contract to closing
    return pd.DataFrame({
        "list_date": (sale - pd.to_timedelta(dom + closing, unit="D")).dt.strftime("%Y-%m-%d"),
        "sale_date": sale.dt.strftime("%Y-%m-%d"),
        "days_on_market": dom,
    })


def build_context(kaggle):
    """Clean version of the listing feed, one row per Kaggle sale."""
    homes = kaggle.drop(columns=[TARGET], errors="ignore").reset_index(drop=True)
    macro = macro_monthly()
    rng = _rng(5)
    fake = Faker("en_US")
    fake.seed_instance(SEED + 1)
    agents = [(fake.name(), a) for a in [f"{fake.last_name()} Realty" for _ in range(9)] for _ in range(5)]
    pick = rng.integers(0, len(agents), len(homes))
    base = pd.DataFrame({
        "listing_id": [f"AMS{100000 + i}" for i in rng.permutation(len(homes))],
        "Id": homes["Id"],
        "property_type": homes["BldgType"].map(PROPERTY_TYPE),
        "listing_agent": [agents[i][0] for i in pick],
        "agency": [agents[i][1] for i in pick],
    })
    ctx = pd.concat([base, market_block(homes, macro), location_block(homes), renovation_block(homes)], axis=1)
    return ctx, macro


def add_entry_errors(ctx):
    """Turn the clean feed into what agents would actually upload.

    Returns the dirty feed plus a log of every defect, so that cleaning can be
    scored against the truth instead of judged by eye.
    """
    rng = _rng(6)
    df = ctx.copy()
    n = len(df)
    log = []

    def note(rows, column, defect):
        log.extend({"listing_id": df.at[i, "listing_id"], "column": column, "defect": defect} for i in rows)

    def sample(rate, pool=None):
        pool = np.arange(n) if pool is None else np.asarray(pool)
        return rng.choice(pool, size=max(int(round(rate * len(pool))), 1), replace=False)

    rows = sample(0.30)
    for i in rows:
        df.at[i, "property_type"] = rng.choice(PROPERTY_TYPE_TYPED_AS[df.at[i, "property_type"]])
    note(rows, "property_type", "label variant")

    # two agencies export US-style dates
    us = np.flatnonzero(df["agency"].isin(sorted(df["agency"].unique())[:2]))
    for c in ("list_date", "sale_date"):
        df.loc[us, c] = pd.to_datetime(df.loc[us, c]).dt.strftime("%m/%d/%Y")
    note(us, "list_date/sale_date", "US date format")

    rows = sample(0.010)
    df.loc[rows, "dist_school_km"] = (df.loc[rows, "dist_school_km"] * 1000).round()
    note(rows, "dist_school_km", "entered in metres")

    rows = sample(0.007)
    df.loc[rows, "days_on_market"] *= -1
    note(rows, "days_on_market", "negative")

    rows = sample(0.02, np.flatnonzero(df["renovation_year"].notna()))
    df.loc[rows, "renovation_year"] += 100
    note(rows, "renovation_year", "wrong century")

    rows = sample(0.020, np.flatnonzero(df["renovation_cost_usd"].notna()))
    df.loc[rows, "renovation_cost_usd"] *= 100
    note(rows, "renovation_cost_usd", "extra zeros")

    for c, rate in {"dist_transit_km": 0.030, "dist_hospital_km": 0.020, "days_on_market": 0.025}.items():
        rows = sample(rate)
        df.loc[rows, c] = np.nan
        note(rows, c, "missing")
    rows = sample(0.010)
    df.loc[rows, ["latitude", "longitude"]] = np.nan
    note(rows, "latitude/longitude", "missing")

    # the same home posted twice under a new listing id, usually by a second agent
    rows = sample(0.020)
    copy = df.loc[rows].copy()
    copy["listing_id"] = [f"AMS{200000 + k}" for k in range(len(copy))]
    copy["listing_agent"] = rng.permutation(copy["listing_agent"].to_numpy())
    log.extend({"listing_id": x, "column": "row", "defect": "reposted listing"} for x in copy["listing_id"])
    rows = sample(0.005)
    exact = df.loc[rows].copy()
    note(rows, "row", "exact duplicate")

    dirty = pd.concat([df, copy, exact]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return dirty, pd.DataFrame(log)
