"""Modules 5-6: compare models, check the winner on later sales, save the service model."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from valuation.config import MODELS, REPORTS, TEST_END, TRAIN_END
from valuation.data import load_clean
from valuation.evaluation import cv_predictions, fold_scores, metrics, paired_test
from valuation.features import SELECTED, build_features
from valuation.model import PriceModel, candidates
from valuation.service import RANGE_CHECKED
from valuation.splits import split_sales

VERSION = "1.0.0"
CHOSEN = "Blend (Ridge + XGBoost)"


def coverage(model, sales):
    e, a = model.estimate(sales), sales["SalePrice"]
    out = {f"coverage_{lv}": float(((a >= e[f"low_{lv}"]) & (a <= e[f"high_{lv}"])).mean()) for lv in (80, 90)}
    out["median_half_width_80"] = float(e["half_width_pct"].median())
    return out


def home_defaults(sales):
    """Typical values used when a user leaves a field blank, by neighbourhood."""
    F = build_features(sales)
    g = F.groupby("neighborhood")
    out = {}
    for hood, part in g:
        row = part[["amenity_score", "dist_university_km", "lot_area_m2"]].median().round(2).to_dict()
        row["zoning"] = part["zoning"].mode().iat[0]
        row["median_price"] = float(sales.loc[part.index, "SalePrice"].median())
        row["sales"] = len(part)
        out[hood] = row
    return out


def main():
    df = load_clean()
    train, test, live = split_sales(df)
    X = build_features(train)
    models = candidates()

    pred = cv_predictions(models, X, train["SalePrice"])
    scores = fold_scores(pred)
    summary = scores.drop(columns="fold").groupby("model").mean().sort_values("RMSLE")
    print(summary.round(4).to_string())
    tests = pd.DataFrame([paired_test(scores, CHOSEN, m) for m in summary.index if m != CHOSEN])
    print(tests.round(4).to_string())

    later = {}
    for name, m in models.items():
        m.fit(X, np.log(train["SalePrice"]))
        later[name] = metrics(test["SalePrice"], np.exp(m.predict(build_features(test))))
    later = pd.DataFrame(later).T.loc[summary.index]
    print(later.round(4).to_string())

    out = REPORTS / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / "cv_predictions.csv", index=False)
    scores.to_csv(out / "cv_fold_scores.csv", index=False)
    summary.to_csv(out / "cv_summary.csv")
    tests.to_csv(out / "paired_tests.csv", index=False)
    later.to_csv(out / "test_scores.csv")

    # intervals are judged on the test period by a model that never saw it
    check = PriceModel().fit(train)
    test_cov = coverage(check, test)
    print("test coverage", test_cov)

    # what goes live is refitted on everything known at the end of 2009
    known = pd.concat([train, test], ignore_index=True)
    final = PriceModel().fit(known).finalize(known)
    oof = metrics(final.oof_["actual"], final.oof_["predicted"])
    final.meta = {
        "version": VERSION, "model": CHOSEN, "features": SELECTED,
        "selected_on_sales_until": TRAIN_END, "trained_on_sales_until": TEST_END,
        "n_train": len(known), "cv": {k: round(float(v), 4) for k, v in oof.items()},
        "test": {k: round(float(v), 4) for k, v in {**later.loc[CHOSEN], **test_cov}.items()},
        "confidence_cuts": final.confidence_cuts_,
        "neighborhoods": home_defaults(known),
        "ranges": {c: [float(q) for q in build_features(known)[c].quantile([0.01, 0.99])] for c in RANGE_CHECKED},
    }
    final.save()
    (MODELS / "model_card.json").write_text(json.dumps(
        {k: v for k, v in final.meta.items() if k not in ("neighborhoods", "ranges")}, indent=2) + "\n")
    print("saved, live 2010:", {k: round(v, 4) for k, v in metrics(live["SalePrice"], final.predict(live)).items()},
          coverage(final, live))


if __name__ == "__main__":
    main()
