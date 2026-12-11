"""Module 5: candidate models, the deployed blend and its prediction intervals."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .config import MODELS, SEED
from .features import SELECTED, build_features, linear_preprocessor, tree_preprocessor

# total area = living + basement, so plain least squares cannot separate the three
COLLINEAR = ["total_area_m2"]


def load_params():
    path = MODELS / "best_params.json"
    return json.loads(path.read_text()) if path.exists() else {}


class NeighborhoodMedian(BaseEstimator, RegressorMixin):
    """What an agent does on the back of an envelope: local price per m2 times area."""

    def fit(self, X, y):
        rate = np.asarray(y) - np.log(X["living_area_m2"])
        self.rates_ = rate.groupby(X["neighborhood"]).median()
        self.default_ = float(rate.median())
        return self

    def predict(self, X):
        rate = X["neighborhood"].map(self.rates_).fillna(self.default_).astype(float)
        return (rate + np.log(X["living_area_m2"])).to_numpy()


class Blend(BaseEstimator, RegressorMixin):
    """Equal-weight average in log space, i.e. geometric mean of the two prices."""

    def __init__(self, linear, tree):
        self.linear = linear
        self.tree = tree

    def fit(self, X, y):
        self.linear_ = clone(self.linear).fit(X, y)
        self.tree_ = clone(self.tree).fit(X, y)
        return self

    def predict(self, X):
        return (self.linear_.predict(X) + self.tree_.predict(X)) / 2


def linear_model(estimator, columns=SELECTED):
    return Pipeline([("prep", linear_preprocessor(columns)), ("model", estimator)])


def tree_model(estimator, columns=SELECTED):
    return Pipeline([("prep", tree_preprocessor(columns, SEED)), ("model", estimator)])


def xgb(**kw):
    base = dict(n_estimators=800, learning_rate=0.03, max_depth=3, min_child_weight=3,
                subsample=0.7, colsample_bytree=0.3, reg_lambda=1.0, random_state=SEED, n_jobs=1)
    return XGBRegressor(**{**base, **kw})


def lgbm(**kw):
    from lightgbm import LGBMRegressor  # training only, the deployed service does not need it
    base = dict(n_estimators=700, learning_rate=0.03, num_leaves=12, min_child_samples=12,
                subsample=0.7, subsample_freq=1, colsample_bytree=0.3, reg_lambda=1.0,
                random_state=SEED, n_jobs=1, verbose=-1)
    return LGBMRegressor(**{**base, **kw})


def make_blend(params=None, columns=SELECTED):
    p = load_params() if params is None else params
    return Blend(linear_model(Ridge(**p.get("Ridge", {"alpha": 10.0})), columns),
                 tree_model(xgb(**p.get("XGBoost", {})), columns))


def candidates(params=None, columns=SELECTED):
    p = load_params() if params is None else params
    plain = [c for c in columns if c not in COLLINEAR]
    return {
        "Neighbourhood baseline": NeighborhoodMedian(),
        "Linear": linear_model(LinearRegression(), plain),
        "Ridge": linear_model(Ridge(**p.get("Ridge", {"alpha": 10.0})), columns),
        "Lasso": linear_model(Lasso(**{"max_iter": 50_000, **p.get("Lasso", {"alpha": 7e-4})}), columns),
        "Random Forest": tree_model(RandomForestRegressor(
            **{"n_estimators": 400, "max_features": 0.35, "min_samples_leaf": 2,
               "random_state": SEED, "n_jobs": -1, **p.get("Random Forest", {})}), columns),
        "XGBoost": tree_model(xgb(**p.get("XGBoost", {})), columns),
        "LightGBM": tree_model(lgbm(**p.get("LightGBM", {})), columns),
        "Blend (Ridge + XGBoost)": make_blend(p, columns),
    }


# Prediction intervals -----------------------------------------------------------

def _spread_features(F, log_pred):
    return pd.DataFrame({
        "log_pred": log_pred,
        "quality": F["overall_quality"].to_numpy(),
        "condition": F["overall_condition"].to_numpy(),
        "age": F["property_age"].to_numpy(),
        "area": F["living_area_m2"].to_numpy(),
        "lot": np.log(F["lot_area_m2"].to_numpy()),
    })


class SpreadModel(BaseEstimator, RegressorMixin):
    """Predicts how large the error tends to be for a home like this one."""

    def fit(self, F, log_pred, abs_resid):
        self.model_ = RandomForestRegressor(n_estimators=200, min_samples_leaf=40, max_features=0.5,
                                            random_state=SEED, n_jobs=1)
        # cap extreme misses, one odd sale should not define its whole leaf
        self.model_.fit(_spread_features(F, log_pred), np.minimum(abs_resid, np.quantile(abs_resid, 0.98)))
        return self

    def predict(self, F, log_pred):
        return self.model_.predict(_spread_features(F, log_pred))


def oof_log_predictions(model, F, log_price, n_splits=10, seed=SEED):
    out = np.empty(len(F))
    for tr, va in KFold(n_splits, shuffle=True, random_state=seed).split(F):
        out[va] = clone(model).fit(F.iloc[tr], log_price.iloc[tr]).predict(F.iloc[va])
    return out


def rolling_log_predictions(model, sales, F, log_price, first="2007-01-01", months=6):
    """Walk-forward predictions: each half-year is priced by a model trained on the past only."""
    out = np.full(len(F), np.nan)
    block = np.full(len(F), "", dtype=object)
    date = sales["sale_date"]
    for start in pd.date_range(first, date.max(), freq=f"{months}MS"):
        past = (date < start).to_numpy()
        now = ((date >= start) & (date < start + pd.DateOffset(months=months))).to_numpy()
        if now.sum() < 50:  # too few sales for a tail quantile
            continue
        out[now] = clone(model).fit(F[past], log_price[past]).predict(F[now])
        block[now] = f"{start.year}H{1 if start.month < 7 else 2}"
    return out, block


def conformal_bounds(scores, level):
    """Lower/upper quantiles of signed scores with the finite-sample correction."""
    n, tail = len(scores), (1 - level) / 2
    s = np.sort(scores)
    k = int(np.floor(tail * (n + 1)))
    k = max(k, 1)
    return s[k - 1], s[n - k]


class PriceModel:
    """Point estimate + calibrated interval + additive explanation."""

    levels = (0.80, 0.90)

    def __init__(self, model=None, columns=SELECTED):
        self.model = model
        self.columns = list(columns)
        self.meta = {}

    def fit(self, sales, columns=None):
        F = build_features(sales)[self.columns]
        y = np.log(sales["SalePrice"])
        self.model_ = clone(self.model or make_blend(columns=self.columns)).fit(F, y)

        # calibration uses out-of-fold errors, so no sales have to be set aside
        oof = oof_log_predictions(self.model_, F, y)
        resid = y.to_numpy() - oof
        spread = np.empty(len(F))
        for tr, va in KFold(10, shuffle=True, random_state=SEED + 1).split(F):
            spread[va] = SpreadModel().fit(F.iloc[tr], oof[tr], np.abs(resid[tr])).predict(F.iloc[va], oof[va])
        self.spread_ = SpreadModel().fit(F, oof, np.abs(resid))

        # Random folds hide the half-year swings of the market, so bounds built on them are
        # too narrow for future sales. Calibrate on walk-forward errors instead and require
        # the interval to hold in the worst half-year seen so far.
        ahead, block = rolling_log_predictions(self.model_, sales, F, y)
        seen = ~np.isnan(ahead)
        score = (y.to_numpy() - ahead)[seen] / self.spread_.predict(F[seen], ahead[seen])
        groups = pd.Series(score).groupby(block[seen])
        self.bounds_ = {}
        for lv in self.levels:
            per_block = np.array([conformal_bounds(g.to_numpy(), lv) for _, g in groups])
            self.bounds_[lv] = (float(per_block[:, 0].min()), float(per_block[:, 1].max()))
        self.pooled_bounds_ = {lv: conformal_bounds(resid / spread, lv) for lv in self.levels}

        lo, hi = self.bounds_[0.80]
        width = (np.exp(hi * spread) - np.exp(lo * spread)) / 2
        self.confidence_cuts_ = tuple(float(q) for q in np.quantile(width, [1 / 3, 0.85]))
        self.oof_ = pd.DataFrame({"Id": sales["Id"].to_numpy(), "actual": np.exp(y.to_numpy()),
                                  "predicted": np.exp(oof)})
        return self

    def features(self, homes):
        return build_features(homes)[self.columns]

    def predict(self, homes):
        return np.exp(self.model_.predict(self.features(homes)))

    def estimate(self, homes):
        F = self.features(homes)
        log_pred = self.model_.predict(F)
        spread = self.spread_.predict(F, log_pred)
        out = pd.DataFrame({"estimate": np.exp(log_pred)}, index=homes.index)
        for lv, (lo, hi) in self.bounds_.items():
            out[f"low_{lv * 100:.0f}"] = np.exp(log_pred + lo * spread)
            out[f"high_{lv * 100:.0f}"] = np.exp(log_pred + hi * spread)
        half = (out["high_80"] - out["low_80"]) / 2 / out["estimate"]
        out["half_width_pct"] = half
        a, b = self.confidence_cuts_
        out["confidence"] = np.select([half <= a, half <= b], ["High", "Medium"], "Low")
        return out

    def explain(self, home):
        """Percentage effect of each feature on one price, relative to the average home.

        Both halves of the blend are additive in log price (linear terms and TreeSHAP),
        so their average is too: estimate = base * product(1 + effect).
        """
        import xgboost
        F = self.features(home)
        lin, tree = self.model_.linear_, self.model_.tree_
        prep, reg = lin.named_steps["prep"], lin.named_steps["model"]
        z = np.asarray(prep.transform(F))[0]
        names = prep.named_steps["cols"].get_feature_names_out()
        part = pd.Series(reg.coef_ * (z - self.linear_mean_), index=names)
        cats = [c for c in self.columns if c not in names]

        def owner(col):
            return col if col in self.columns else next(c for c in cats if col.startswith(c + "_"))

        linear = part.groupby(owner).sum()
        linear_base = reg.intercept_ + float(reg.coef_ @ self.linear_mean_)

        Xt = tree.named_steps["prep"].transform(F)
        shap = tree.named_steps["model"].get_booster().predict(xgboost.DMatrix(Xt), pred_contribs=True)[0]
        trees = pd.Series(shap[:-1], index=Xt.columns)
        effect = linear.add(trees, fill_value=0) / 2
        base = (linear_base + shap[-1]) / 2
        return float(np.exp(base)), effect.sort_values(key=np.abs, ascending=False)

    def finalize(self, sales):
        """Store the averages `explain` is measured against."""
        Z = np.asarray(self.model_.linear_.named_steps["prep"].transform(self.features(sales)))
        self.linear_mean_ = Z.mean(axis=0)
        return self

    def save(self, path=None):
        joblib.dump(self, path or MODELS / "price_model.joblib", compress=3)

    @staticmethod
    def load(path=None):
        return joblib.load(path or MODELS / "price_model.joblib")
