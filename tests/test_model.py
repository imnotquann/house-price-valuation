import numpy as np
import pandas as pd
import pytest

from valuation.evaluation import business_cost, metrics
from valuation.features import SELECTED, amenity_score, build_features, drop_high_vif, vif_table
from valuation.model import conformal_bounds, rolling_log_predictions
from valuation.splits import split_sales


def test_split_is_chronological(sales):
    train, test, live = split_sales(sales)
    assert train["sale_date"].max() < test["sale_date"].min()
    assert test["sale_date"].max() < live["sale_date"].min()
    assert len(train) + len(test) + len(live) == len(sales) - 2


def test_features_do_not_use_the_price(sales):
    pd.testing.assert_frame_equal(build_features(sales), build_features(sales.drop(columns="SalePrice")))


def test_selected_features_exist_and_are_complete(sales):
    F = build_features(sales)[SELECTED]
    assert not F.isna().any().any()


def test_amenity_score_falls_with_distance(sales):
    far = sales.copy()
    dist = [c for c in far if c.startswith("dist_")]
    far[dist] = far[dist] + 1
    assert (amenity_score(far) < amenity_score(sales)).all()
    assert amenity_score(sales).between(0, 100).all()


def test_vif_spots_an_exact_sum():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"]).assign(total=lambda d: d["a"] + d["b"])
    assert np.isinf(vif_table(X)).all()
    kept, _ = drop_high_vif(X)
    assert len(kept) == 2


def test_metrics_by_hand():
    m = metrics([100, 200], [110, 180])
    assert m["MAE"] == pytest.approx(15)
    assert m["RMSE"] == pytest.approx(np.sqrt(250))
    assert m["MAPE"] == pytest.approx(0.10)
    assert m["R2"] == pytest.approx(0.9)


def test_business_cost():
    cost = business_cost([100_000] * 4, [104_000, 96_000, 115_000, 85_000])
    assert list(cost) == pytest.approx([0, 0, 3_000, 5_000])


def test_conformal_bounds_cover():
    rng = np.random.default_rng(1)
    hits = []
    for _ in range(300):
        lo, hi = conformal_bounds(rng.normal(size=200), 0.9)
        hits.append(np.mean((lo <= (z := rng.normal(size=200))) & (z <= hi)))
    assert 0.89 < np.mean(hits) < 0.92


def test_walk_forward_only_uses_the_past():
    class Spy:
        seen = []

        def get_params(self, deep=True):
            return {}

        def fit(self, X, y):
            Spy.seen.append(X["day"].max())
            self.last = X["day"].max()
            return self

        def predict(self, X):
            assert X["day"].min() > self.last
            return np.zeros(len(X))

        def __sklearn_clone__(self):
            return Spy()

    dates = pd.Series(pd.date_range("2006-01-01", "2009-06-30", freq="D"))
    sales = pd.DataFrame({"sale_date": dates})
    X = pd.DataFrame({"day": np.arange(len(dates))})
    out, block = rolling_log_predictions(Spy(), sales, X, pd.Series(np.zeros(len(dates))))
    assert len(Spy.seen) == 5 and set(block) >= {"2007H1", "2009H1"}
    assert np.isnan(out[(dates < "2007-01-01").to_numpy()]).all()


def test_intervals_are_ordered(model, sales):
    e = model.estimate(sales)
    assert (e["low_90"] <= e["low_80"]).all() and (e["low_80"] < e["estimate"]).all()
    assert (e["estimate"] < e["high_80"]).all() and (e["high_80"] <= e["high_90"]).all()


def test_unseen_sales_meet_the_kpis(model, sales):
    _, _, live = split_sales(sales)
    m = metrics(live["SalePrice"], model.predict(live))
    e = model.estimate(live)
    inside = ((live["SalePrice"] >= e["low_90"]) & (live["SalePrice"] <= e["high_90"])).mean()
    assert m["MAPE"] < 0.10 and abs(m["bias_pct"]) < 0.03
    assert 0.87 <= inside <= 0.95


def test_explanation_adds_up_to_the_estimate(model, sales):
    for i in (0, 500, 1400):
        row = sales.iloc[[i]]
        base, effects = model.explain(row)
        assert base * np.exp(effects.sum()) == pytest.approx(model.predict(row)[0], rel=1e-4)
