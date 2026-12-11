import numpy as np
import pandas as pd

from valuation.cleaning import DISTANCE_COLS, Log, clean_context
from valuation.synthetic import add_entry_errors, build_context


def test_base_table_is_the_kaggle_one(kaggle):
    assert kaggle.shape == (1460, 81)
    assert round(kaggle["SalePrice"].mean(), 2) == 180921.20


def test_generator_is_reproducible(kaggle):
    a, _ = build_context(kaggle)
    b, _ = build_context(kaggle)
    pd.testing.assert_frame_equal(a, b)


def test_generator_ignores_price(kaggle):
    shuffled = kaggle.assign(SalePrice=kaggle["SalePrice"].sample(frac=1, random_state=0).to_numpy())
    a, _ = build_context(kaggle)
    b, _ = build_context(shuffled)
    pd.testing.assert_frame_equal(a, b)


def test_dates_agree_with_kaggle(kaggle):
    ctx, _ = build_context(kaggle)
    sold = pd.to_datetime(ctx["sale_date"])
    assert (sold.dt.year == kaggle["YrSold"]).all() and (sold.dt.month == kaggle["MoSold"]).all()
    assert (sold.dt.dayofweek < 5).all()
    assert (pd.to_datetime(ctx["list_date"]) < sold).all()


def test_cleaning_undoes_every_recoverable_error(kaggle):
    truth, _ = build_context(kaggle)
    dirty, _ = add_entry_errors(truth)
    fixed = clean_context(dirty, kaggle, Log()).set_index("Id").sort_index()
    truth = truth.set_index("Id").sort_index()
    assert len(fixed) == len(truth)
    for c in ("property_type", "dist_school_km", "renovation_year"):
        same = (fixed[c] == truth[c]) | (fixed[c].isna() & truth[c].isna())
        assert same.all(), c
    was_missing = dirty.drop_duplicates("Id").set_index("Id")["days_on_market"].isna().reindex(truth.index)
    assert (fixed["days_on_market"] == truth["days_on_market"])[~was_missing].all()
    assert np.allclose(fixed["renovation_cost_usd"], truth["renovation_cost_usd"].fillna(0))


def test_clean_table_is_plausible(sales):
    assert sales["Id"].is_unique and len(sales) == 1460
    assert sales.drop(columns="renovation_year").notna().all().all()
    assert (sales["days_on_market"] >= 2).all()
    assert sales[DISTANCE_COLS].apply(lambda s: s.between(0, 15)).all().all()
    assert set(sales.loc[sales["is_outlier"], "Id"]) == {524, 1299}
