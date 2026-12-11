"""Module 7: data drift, rolling error and the retraining rule."""
import numpy as np
import pandas as pd

from .evaluation import metrics
from .features import CATEGORICAL, build_features

# These follow the calendar by construction, so "drift" in them carries no information.
CALENDAR = ["mortgage_rate_pct", "price_index", "unemployment_pct"]

TRIGGERS = {
    "mape_ratio": 1.25,       # rolling MAPE vs. the error seen on the test period
    "consecutive": 2,         # ... for this many checks in a row
    "abs_bias": 0.05,         # rolling median % error
    "coverage_90_min": 0.80,  # share of sales inside the 90 % range
    "drift_share": 0.30,      # share of features that drifted
    "max_age_months": 12,
    "bad_value_share": 0.05,  # share of rows with a value never seen in training
}


def _bins(ref, n_bins=8):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 4:  # counts and flags: one bin per value
        values = np.unique(ref)
        edges = np.concatenate([[values[0] - 0.5], (values[:-1] + values[1:]) / 2, [values[-1] + 0.5]])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _shares(ref, cur, categorical):
    if categorical:
        levels = ref.value_counts()
        common = levels[levels >= 0.02 * len(ref)].index  # pool rare levels
        r = ref.where(ref.isin(common), "other").value_counts()
        c = cur.where(cur.isin(common), "other").value_counts()
        idx = r.index.union(c.index)
        a, b = r.reindex(idx, fill_value=0).to_numpy(), c.reindex(idx, fill_value=0).to_numpy()
    else:
        edges = _bins(ref.to_numpy(float))
        a = np.histogram(ref, edges)[0]
        b = np.histogram(cur, edges)[0]
    # half a count per cell keeps empty bins finite
    return (a + 0.5) / (a.sum() + 0.5 * len(a)), (b + 0.5) / (b.sum() + 0.5 * len(b))


def psi(ref, cur, categorical=False):
    """Population stability index."""
    p, q = _shares(pd.Series(ref).reset_index(drop=True), pd.Series(cur).reset_index(drop=True), categorical)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_limit(ref, n, categorical=False, draws=300, q=0.99, seed=0):
    """PSI that a window of n sales reaches by chance alone.

    The usual 0.1 / 0.2 rule assumes thousands of rows. With 40 sales in a window PSI
    passes 0.2 routinely without any drift, so the limit is simulated for the window size.
    """
    rng = np.random.default_rng(seed)
    ref = pd.Series(ref).reset_index(drop=True)
    null = [psi(ref, ref.iloc[rng.integers(0, len(ref), n)], categorical) for _ in range(draws)]
    return max(float(np.quantile(null, q)), 0.10)


def drift_table(reference, current, columns, seed=0):
    R, C = build_features(reference)[columns], build_features(current)[columns]
    rows = []
    for c in [c for c in columns if c not in CALENDAR]:
        cat = c in CATEGORICAL
        value, limit = psi(R[c], C[c], cat), psi_limit(R[c], len(C), cat, seed=seed)
        rows.append({"feature": c, "psi": value, "limit": limit, "drift": value > limit})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def score_sales(model, sales):
    e = model.estimate(sales)
    out = sales[["Id", "sale_date", "Neighborhood", "SalePrice"]].copy()
    out["estimate"], out["low_90"], out["high_90"] = e["estimate"], e["low_90"], e["high_90"]
    out["pct_error"] = out["estimate"] / out["SalePrice"] - 1
    out["inside_90"] = out["SalePrice"].between(out["low_90"], out["high_90"])
    return out.sort_values("sale_date", kind="stable").reset_index(drop=True)


def rolling_error(scored, window=50, step=None):
    """Error over the last `window` sales. Counted in sales, not months, because winter months
    have about ten closings and would give a useless average."""
    step = step or window // 2
    rows = []
    for end in range(window, len(scored) + 1, step):
        w = scored.iloc[end - window:end]
        m = metrics(w["SalePrice"], w["estimate"])
        rows.append({"until": w["sale_date"].iloc[-1], "sales": len(w), "RMSE": m["RMSE"], "MAE": m["MAE"],
                     "MAPE": m["MAPE"], "median_bias": float(w["pct_error"].median()),
                     "coverage_90": float(w["inside_90"].mean())})
    return pd.DataFrame(rows)


def bad_values(reference, current, columns=("living_area_m2", "lot_area_m2", "total_area_m2")):
    """Share of incoming rows below half the smallest or above twice the largest training value."""
    R, C = build_features(reference), build_features(current)
    return {c: float(((C[c] < R[c].min() / 2) | (C[c] > R[c].max() * 2)).mean()) for c in columns}


def check_triggers(errors, drift, baseline_mape, age_months, bad=None, rules=TRIGGERS):
    """Returns (status, reasons). Status is OK, WATCH, RETRAIN or DATA ISSUE."""
    performance, notices = [], []
    k = rules["consecutive"]
    last = errors.tail(k)

    if len(last) == k and (last["MAPE"] > rules["mape_ratio"] * baseline_mape).all():
        performance.append(f"MAPE above {rules['mape_ratio'] * baseline_mape:.1%} in the last {k} checks")
    elif len(last) and last["MAPE"].iloc[-1] > rules["mape_ratio"] * baseline_mape:
        notices.append(f"MAPE {last['MAPE'].iloc[-1]:.1%} in the latest check")

    if len(last) == k and (last["median_bias"].abs() > rules["abs_bias"]).all():
        performance.append(f"estimates off by {last['median_bias'].iloc[-1]:+.1%} on average, {k} checks in a row")
    elif len(last) and abs(last["median_bias"].iloc[-1]) > rules["abs_bias"]:
        notices.append(f"bias {last['median_bias'].iloc[-1]:+.1%} in the latest check")

    if len(last) == k and (last["coverage_90"] < rules["coverage_90_min"]).all():
        performance.append("90 % range covers fewer than 80 % of sales")
    if age_months >= rules["max_age_months"]:
        performance.append(f"model is {age_months} months old")

    share = float(drift["drift"].mean())
    if share >= rules["drift_share"]:
        worst = ", ".join(drift[drift["drift"]]["feature"].head(3))
        notices.append(f"{share:.0%} of features drifted ({worst}, ...)")

    # Drift on its own is a reason to look, not to retrain: prices may still be right.
    status = "RETRAIN" if performance else "WATCH" if notices else "OK"
    broken = {c: v for c, v in (bad or {}).items() if v > rules["bad_value_share"]}
    if broken:
        # retraining on corrupted input would only teach the model the corruption
        worst = max(broken, key=broken.get)
        status = "DATA ISSUE"
        performance.insert(0, f"{broken[worst]:.0%} of rows have an impossible {worst}; fix the feed before retraining")
    return status, performance + notices


# Simulated incidents ------------------------------------------------------------
# 2010 turned out to be a calm year, so these show that the alarms do ring.

def scenario(live, name, seed=0):
    df = live.copy()
    if name == "price_jump":  # market rises 1.5 % a month from January
        month = df["sale_date"].dt.month
        df["SalePrice"] = df["SalePrice"] * 1.015**month
    elif name == "new_segment":  # platform starts serving mostly newer, larger homes
        w = np.where(df["Neighborhood"].isin(["NridgHt", "StoneBr", "NoRidge", "Somerst", "Timber"]), 8.0, 1.0)
        df = df.sample(len(df), replace=True, weights=w, random_state=seed).sort_values("sale_date")
    elif name == "unit_bug":  # one feed sends square metres where square feet are expected
        hit = np.random.default_rng(seed).random(len(df)) < 0.4
        areas = ["GrLivArea", "TotalBsmtSF"]
        df[areas] = df[areas].astype(float)
        df.loc[hit, areas] *= 0.092903
    elif name != "actual":
        raise ValueError(name)
    return df.reset_index(drop=True)


SCENARIOS = {
    "actual": "Sales of Jan-Jul 2010 as they happened",
    "price_jump": "Simulated: market rises 1.5 % a month",
    "new_segment": "Simulated: mostly high-end subdivisions",
    "unit_bug": "Simulated: 40 % of areas sent in m2 instead of sq ft",
}
