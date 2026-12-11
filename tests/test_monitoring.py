import numpy as np
import pandas as pd

from valuation.monitoring import bad_values, check_triggers, drift_table, psi, psi_limit, rolling_error, scenario, score_sales
from valuation.splits import split_sales

CALM = pd.DataFrame({"feature": list("abcd"), "psi": 0.0, "limit": 0.1, "drift": False})


def errors(mape=0.08, bias=0.0, cover=0.92, n=3):
    return pd.DataFrame({"MAPE": [mape] * n, "median_bias": [bias] * n, "coverage_90": [cover] * n})


def test_psi_zero_for_same_data_and_large_for_shift():
    x = np.random.default_rng(0).normal(size=1000)
    assert psi(x, x) < 1e-6
    assert psi(x, x + 1) > 0.5


def test_small_windows_get_a_wider_limit():
    x = pd.Series(np.random.default_rng(0).normal(size=1000))
    assert psi_limit(x, 30) > psi_limit(x, 300)


def test_status_rules():
    assert check_triggers(errors(), CALM, 0.09, 3)[0] == "OK"
    assert check_triggers(errors(mape=0.13), CALM, 0.09, 3)[0] == "RETRAIN"
    assert check_triggers(errors(mape=0.13, n=1), CALM, 0.09, 3)[0] == "WATCH"
    assert check_triggers(errors(bias=-0.07), CALM, 0.09, 3)[0] == "RETRAIN"
    assert check_triggers(errors(cover=0.7), CALM, 0.09, 3)[0] == "RETRAIN"
    assert check_triggers(errors(), CALM, 0.09, 12)[0] == "RETRAIN"
    assert check_triggers(errors(), CALM.assign(drift=True), 0.09, 3)[0] == "WATCH"
    assert check_triggers(errors(mape=0.2), CALM, 0.09, 3, {"living_area_m2": 0.3})[0] == "DATA ISSUE"


def test_scenarios_end_to_end(model, sales):
    train, test, live = split_sales(sales)
    ref = pd.concat([train, test], ignore_index=True)
    got = {}
    for name in ("actual", "price_jump", "new_segment", "unit_bug"):
        s = scenario(live, name)
        got[name] = check_triggers(rolling_error(score_sales(model, s)), drift_table(ref, s, model.meta["features"]),
                                   model.meta["test"]["MAPE"], 7, bad_values(ref, s))[0]
    assert got == {"actual": "OK", "price_jump": "RETRAIN", "new_segment": "WATCH", "unit_bug": "DATA ISSUE"}
