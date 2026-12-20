# DemandLens

**Retail demand forecasting and inventory intelligence from transaction history.**

DemandLens turns transaction-level retail data into product-level demand series, compares simple forecasting baselines with machine-learning models, and demonstrates how forecast outputs can support transparent inventory decisions.

> **Status:** Portfolio MVP scaffold. No performance numbers are published until the data pipeline and rolling evaluation have been run successfully.

## Dataset

This project uses [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), a two-year UK online retail transaction dataset containing 1,067,371 records. The source dataset is licensed CC BY 4.0. The project does not redistribute the raw workbook; download it separately and retain attribution.

Citation: Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D.

## Questions

- How predictable is daily demand for an individual product?
- Do seasonal-naive and machine-learning models perform differently across products?
- How does accuracy change across 7-, 14-, and 28-day horizons?
- How do lead time and service-level assumptions affect reorder points?

## Workflow

1. Download and inspect the original workbook.
2. Clean cancellations, returns, invalid quantities/prices, and missing product identifiers; publish counts for every exclusion.
3. Aggregate positive fulfilled quantities to daily product-level demand.
4. Build lagged, rolling, and calendar features using historical observations only.
5. Compare naive and seasonal-naive baselines with a tree-based regressor.
6. Use chronological holdouts / rolling-origin backtesting, never random shuffling.
7. Report MAE, RMSE, and WAPE with caveats for sparse or intermittent demand.
8. Simulate an illustrative reorder point using explicitly visible lead-time and service-level assumptions.

## Quick start (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python scripts\download_data.py
python scripts\prepare_data.py --top-products 20
python scripts\evaluate.py --horizon 28 --models hist_gradient_boosting,random_forest --folds 3
pytest -q
streamlit run app\streamlit_app.py
```

The source workbook is about 43.5 MB. Download and processing can take several minutes and need additional disk space. The raw file is gitignored. To include XGBoost as an additional model, install it with `pip install -e ".[boost]"` and add `xgboost` to the `--models` argument.

## Evaluation principles

- Hold out the most recent dates; do not shuffle time series.
- Build all lag and rolling features from data available at the forecast origin.
- Compare all learned models to simple baselines.
- Tune only within the training window.
- Report metrics per product and horizon, not only a pooled average.
- Do not claim inventory savings without a backtested inventory simulation and explicit cost assumptions.

## Repository layout

```text
data/raw/             Downloaded UCI workbook (gitignored)
data/processed/       Daily demand CSV (gitignored)
notebooks/            Exploratory analysis
src/demandlens/       Data prep, features, forecasts, metrics, inventory
app/                  Streamlit dashboard
scripts/              Download, preparation, evaluation
reports/              Generated metrics and plots
```

## Forecast methodology

The current baseline uses lag-1/7/14/28, rolling means and standard deviation, and calendar features. All lagged features are shifted so the target day is excluded from its own predictors. Multi-step forecasts are recursive: each predicted day is added to the history used to build the next day's features. Rolling-origin evaluation keeps each validation horizon strictly after its training period.

No model is assumed to be best in advance. Compare the measured results for each product and horizon. For intermittent-demand products, WAPE can be unstable or undefined when actual demand sums to zero; inspect MAE and the raw forecast plots as well.

## Licence and attribution

Original code is MIT licensed (see `LICENSE`). Online Retail II is CC BY 4.0 and requires attribution. The dataset licence does not automatically apply to project code.
