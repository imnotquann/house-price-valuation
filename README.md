# House price estimates for Ames, Iowa

Estimates the market price of a home, with a range that says how sure the estimate is. Business Analytics group project.

- **API:** https://ames-valuation-api.onrender.com ([documentation](https://ames-valuation-api.onrender.com/docs))
- **Valuation tool and monitoring:** https://ames-house-valuation.streamlit.app

## Results

Selected on sales from January 2006 to June 2009 (5-fold cross-validation, repeated 3 times), then checked on later sales.

| | RMSE | MAE | MAPE | R² | within ±10 % |
|---|---|---|---|---|---|
| Neighbourhood price per m² (baseline, CV) | $41,482 | $29,597 | 17.4 % | 0.717 | 40 % |
| **Blend of Ridge and XGBoost (CV)** | **$21,748** | **$13,219** | **7.4 %** | **0.922** | **79 %** |
| Blend, test: July to December 2009 | $19,699 | $14,315 | 9.0 % | 0.941 | 68 % |
| Blend refitted, live: January to July 2010 | $21,205 | $13,899 | 8.3 % | 0.930 | 75 % |

The 90 % range contained the sale price for 95 % of the test sales and 93 % of the 2010 sales.

## Contents

| Module | Where |
|---|---|
| 1 Business problem, synthetic data | `notebooks/01_business_and_data.ipynb`, `valuation/synthetic.py`, `docs/data_dictionary.xlsx` |
| 2 EDA | `notebooks/02_eda.ipynb` |
| 3 Cleaning | `notebooks/03_cleaning.ipynb`, `valuation/cleaning.py` |
| 4 Features | `notebooks/04_features.ipynb`, `valuation/features.py` |
| 5 Models, residuals, ranges | `notebooks/05_models.ipynb`, `valuation/model.py`, `valuation/evaluation.py` |
| 6 Deployment | `api/`, `streamlit_app.py`, `render.yaml` |
| 7 Monitoring | `notebooks/06_monitoring.ipynb`, `valuation/monitoring.py`, `reports/monitoring/evidently_report.html` |

## Run it

Python 3.12. On a Mac, XGBoost and LightGBM also need `brew install libomp`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
make all     # data, training, monitoring, notebooks, tests; about 4 minutes
make app     # valuation tool on http://localhost:8501
make api     # API on http://localhost:8000/docs
```

`make tune` repeats the hyper-parameter search; its result is stored in `models/best_params.json`.

```bash
curl -X POST localhost:8000/estimate -H "Content-Type: application/json" \
  -d '{"neighborhood": "NAmes", "living_area_m2": 130, "year_built": 1965, "overall_quality": 6}'
```

## Deploy

**API on Render.** New > Blueprint, choose the repository. `render.yaml` sets everything, including a random `FEEDBACK_KEY` that protects `POST /sales`. The free tier sleeps after 15 idle minutes, so the first call can take a minute, and its disk is wiped on restart: the prediction log does not survive.

**Tool on Streamlit Community Cloud.** New app, main file `streamlit_app.py`, Python 3.12 under *Advanced settings*, and in *Secrets*:

```toml
API_URL = "https://<your-service>.onrender.com"
```

Without `API_URL`, or if the API does not answer, the app uses its own copy of the model.

## Data

- `data/raw/house_prices.arff`: the Kaggle *House Prices: Advanced Regression Techniques* training set, as published on [OpenML](https://www.openml.org/d/42165). A `train.csv` downloaded from Kaggle can be put in `data/raw/` instead.
- `data/raw/listing_context.csv`, `macro_monthly.csv`: simulated, seed 2026.

## Limits

- Prices are those of 2006-2010 in one small city.
- The synthetic fields were generated without looking at the price, so they cannot improve accuracy. They show how such data would be plugged in.
- Coordinates are approximate.
- The range was widened after it turned out too narrow on the test period; only the 2010 sales are an independent check of it.
- Cost rates and monitoring thresholds are assumptions.
