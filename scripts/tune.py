"""Module 5: hyper-parameter search on the training period (a few minutes)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from valuation.config import MODELS, SEED
from valuation.data import load_clean
from valuation.features import SELECTED, build_features
from valuation.model import lgbm, linear_model, tree_model, xgb
from valuation.splits import split_sales

BOOST = {
    "n_estimators": randint(400, 1400), "learning_rate": loguniform(0.01, 0.06),
    "subsample": uniform(0.5, 0.45), "colsample_bytree": uniform(0.2, 0.5),
    "reg_lambda": loguniform(0.1, 20),
}
SEARCH = {
    "Ridge": (linear_model(Ridge()), {"alpha": np.logspace(-1, 2.5, 29)}, None),
    "Lasso": (linear_model(Lasso(max_iter=50_000)), {"alpha": np.logspace(-4, -2, 29)}, None),
    "Random Forest": (tree_model(RandomForestRegressor(n_estimators=400, random_state=SEED)),
                      {"max_features": uniform(0.2, 0.5), "min_samples_leaf": randint(1, 5)}, 15),
    "XGBoost": (tree_model(xgb()), {**BOOST, "max_depth": randint(2, 5),
                                    "min_child_weight": randint(1, 8)}, 60),
    "LightGBM": (tree_model(lgbm()), {**BOOST, "num_leaves": randint(4, 20),
                                      "min_child_samples": randint(5, 30)}, 60),
}


def main():
    train, _, _ = split_sales(load_clean())
    X, y = build_features(train)[SELECTED], np.log(train["SalePrice"])
    cv = KFold(5, shuffle=True, random_state=SEED)
    best = {}
    for name, (model, space, n_iter) in SEARCH.items():
        space = {f"model__{k}": v for k, v in space.items()}
        args = dict(scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1)
        search = (GridSearchCV(model, space, **args) if n_iter is None
                  else RandomizedSearchCV(model, space, n_iter=n_iter, random_state=SEED, **args))
        search.fit(X, y)
        best[name] = {k.removeprefix("model__"): (int(v) if isinstance(v, (int, np.integer)) else round(float(v), 5))
                      for k, v in search.best_params_.items()}
        print(f"{name:14s} RMSLE {-search.best_score_:.4f}  {best[name]}", flush=True)
    MODELS.mkdir(exist_ok=True)
    (MODELS / "best_params.json").write_text(json.dumps(best, indent=2) + "\n")


if __name__ == "__main__":
    main()
