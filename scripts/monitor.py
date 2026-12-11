"""Module 7: score the 2010 sales, check the triggers, write the monitoring report.

    python scripts/monitor.py                      real 2010 sales
    python scripts/monitor.py --scenario all       plus the simulated incidents
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from valuation.config import MODELS, REPORTS, TEST_END
from valuation.data import load_clean
from valuation.monitoring import SCENARIOS, bad_values, check_triggers, drift_table, rolling_error, scenario, score_sales
from valuation.model import PriceModel
from valuation.splits import split_sales

OUT = REPORTS / "monitoring"


def run(model, reference, live, name):
    sales = scenario(live, name)
    scored = score_sales(model, sales)
    errors = rolling_error(scored)
    drift = drift_table(reference, sales, model.meta["features"])
    end, start = sales["sale_date"].max(), pd.Timestamp(TEST_END)
    age = (end.year - start.year) * 12 + end.month - start.month
    status, reasons = check_triggers(errors, drift, model.meta["test"]["MAPE"], age,
                                     bad_values(reference, sales))
    scored.assign(scenario=name).to_csv(OUT / f"scored_{name}.csv", index=False)
    errors.assign(scenario=name).to_csv(OUT / f"rolling_{name}.csv", index=False)
    drift.assign(scenario=name).to_csv(OUT / f"drift_{name}.csv", index=False)
    return {"scenario": name, "description": SCENARIOS[name], "status": status, "reasons": reasons,
            "last_check": end.date().isoformat(), "drift_share": round(float(drift["drift"].mean()), 3),
            **{k: round(float(v), 4) for k, v in errors.iloc[-1].drop("until").items()}}


def evidently_report(model, reference, live):
    from evidently import DataDefinition, Dataset, Regression, Report
    from evidently.presets import DataDriftPreset, RegressionPreset

    from valuation.features import CATEGORICAL

    def frame(sales, estimate):
        F = model.features(sales).assign(price=sales["SalePrice"].to_numpy(), estimate=estimate)
        return F.astype({c: "object" for c in F.columns.intersection(CATEGORICAL)})

    ref = frame(reference, model.oof_["predicted"].to_numpy())
    cur = frame(live, model.predict(live))
    cats = [c for c in ref if c in CATEGORICAL]
    spec = DataDefinition(categorical_columns=cats, numerical_columns=[c for c in ref if c not in cats],
                          regression=[Regression(target="price", prediction="estimate")])
    result = Report([DataDriftPreset(), RegressionPreset()]).run(
        Dataset.from_pandas(cur, spec), Dataset.from_pandas(ref, spec))
    result.save_html(str(OUT / "evidently_report.html"))


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--scenario", default="actual", choices=[*SCENARIOS, "all"])
    args.add_argument("--no-html", action="store_true", help="skip the Evidently report")
    args = args.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    model = PriceModel.load()
    train, test, live = split_sales(load_clean())
    reference = pd.concat([train, test], ignore_index=True)
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    summary = [run(model, reference, live, n) for n in names]
    (OUT / "status.json").write_text(json.dumps(summary, indent=2) + "\n")
    for s in summary:
        print(f"{s['scenario']:12s} {s['status']:8s} MAPE {s['MAPE']:.3f}  bias {s['median_bias']:+.3f}  "
              f"cover {s['coverage_90']:.2f}  drift {s['drift_share']:.0%}  {'; '.join(s['reasons'])}")
    if not args.no_html:
        evidently_report(model, reference, live)
        print("wrote", OUT / "evidently_report.html")


if __name__ == "__main__":
    main()
