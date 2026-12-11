"""Metrics, cross-validation and the business cost of a wrong estimate."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import RepeatedKFold

from .config import COST, SEED


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    err = predicted - actual
    pct = err / actual
    return {
        "RMSE": np.sqrt(np.mean(err**2)),
        "MAE": np.mean(np.abs(err)),
        "MAPE": np.mean(np.abs(pct)),
        "R2": 1 - np.sum(err**2) / np.sum((actual - actual.mean()) ** 2),
        "RMSLE": np.sqrt(np.mean((np.log(predicted) - np.log(actual)) ** 2)),
        "within_10pct": np.mean(np.abs(pct) <= 0.10),
        "bias_pct": np.mean(pct),
        "cost_per_home": np.mean(business_cost(actual, predicted)),
    }


def business_cost(actual, predicted, cost=COST):
    """Dollar cost of each estimate.

    Under-valuation: the seller gives up `under` of the gap (some is recovered when
    buyers compete). Over-valuation: the listing goes stale; `over` of the gap is lost
    through price cuts and carrying cost. Nothing is charged inside the tolerance.
    """
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    gap = predicted - actual
    free = cost["tolerance"] * actual
    over = np.clip(gap - free, 0, None) * cost["over"]
    under = np.clip(-gap - free, 0, None) * cost["under"]
    return over + under


def make_cv(n_splits=5, n_repeats=3):
    return RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)


def cv_predictions(models, X, price, cv=None):
    """Out-of-fold predictions for several models on identical folds (long format)."""
    cv = cv or make_cv()
    log_price = np.log(price)
    rows = []
    for fold, (tr, va) in enumerate(cv.split(X)):
        for name, model in models.items():
            m = clone(model).fit(X.iloc[tr], log_price.iloc[tr])
            rows.append(pd.DataFrame({
                "model": name, "fold": fold, "row": X.index[va],
                "actual": price.iloc[va].to_numpy(),
                "predicted": np.exp(m.predict(X.iloc[va])),
            }))
    return pd.concat(rows, ignore_index=True)


def fold_scores(pred):
    out = [{"model": m, "fold": f, **metrics(g["actual"], g["predicted"])}
           for (m, f), g in pred.groupby(["model", "fold"])]
    return pd.DataFrame(out)


def paired_test(scores, a, b, metric="RMSLE", n_splits=5):
    """Nadeau-Bengio corrected t-test on the per-fold differences a - b.

    Folds of repeated CV share training data, so the ordinary paired t-test is far
    too optimistic; the correction inflates the variance accordingly.
    """
    w = scores.pivot(index="fold", columns="model", values=metric)
    d = (w[a] - w[b]).to_numpy()
    k = len(d)
    se = np.sqrt((1 / k + 1 / (n_splits - 1)) * d.var(ddof=1))
    t = d.mean() / se
    return {"a": a, "b": b, "mean_diff": d.mean(), "t": t, "p": 2 * stats.t.sf(abs(t), k - 1)}
