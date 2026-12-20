# DemandLens

**Retail demand forecasting and inventory intelligence from transaction history.**

DemandLens turns transaction-level retail data into product-level demand series, compares simple forecasting baselines with machine-learning models, and demonstrates how forecast outputs can support transparent inventory decisions.

> **Status:** Portfolio MVP in active development. No performance numbers are published until the data pipeline and rolling evaluation have been run successfully.

## Dataset

This project uses [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), a two-year UK online retail transaction dataset containing 1,067,371 records. The source dataset is licensed CC BY 4.0. The raw workbook is not committed to this repository.

Citation: Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D.

## Questions

- How predictable is daily demand for an individual product?
- Do seasonal-naive and machine-learning models perform differently across products?
- How does accuracy change across 7-, 14-, and 28-day horizons?
- How do lead time and service-level assumptions affect reorder points?

## Workflow

1. Download and inspect the original workbook.
2. Clean cancellations, returns, invalid quantities/prices, and missing product identifiers; publish counts for every exclusion.
3. Aggregate positive quantities to daily product-level demand and align selected products to the common dataset end, preserving trailing no-sale days for comparable forecast cutoffs.
4. Build lagged, rolling, and calendar features using historical observations only.
5. Compare naive and seasonal-naive baselines with tree-based regressors.
6. Use chronological rolling-origin backtesting, never random shuffling.
7. Report MAE, RMSE, and WAPE with caveats for sparse or intermittent demand.
8. Simulate an illustrative reorder point using explicitly visible lead-time and service-level assumptions.

## Quick start (Windows PowerShell)

Python 3.11 is recommended.

~~~powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python scripts\download_data.py
python scripts\prepare_data.py --top-products 20
python scripts\evaluate.py --horizon 28 --models hist_gradient_boosting,random_forest --folds 3
pytest -q
streamlit run app\streamlit_app.py
~~~

The source archive is approximately 43.5 MB. Download and processing can take several minutes and require disk space. The raw workbook and derived time series are gitignored. To include XGBoost, install it using pip install -e ".[boost]" and add xgboost to the --models argument.

## Forecast methodology

The current baseline uses lag-1/7/14/28, rolling means and standard deviation, and calendar features. Lagged and rolling features are shifted so the target day is excluded from its own predictors. Multi-step forecasts are recursive: each predicted day is added to the history used to build the next day's features. Rolling-origin evaluation keeps each validation horizon strictly after its training period.

Models are not assumed to be best in advance. Compare measured results for each product and horizon. For intermittent-demand products, WAPE can be unstable or undefined when actual demand sums to zero; inspect MAE and forecast plots as well.

## Evaluation principles

- Hold out future dates; do not shuffle time series.
- Build all lag and rolling features from information available at the forecast origin.
- Compare learned models to simple baselines.
- Tune only within the training window.
- Report per-product and per-horizon results, not only pooled averages.
- Do not claim inventory savings without an explicit, tested cost and replenishment simulation.

## Repository layout

~~~text
data/raw/             Downloaded UCI workbook (gitignored)
data/processed/       Daily demand CSV (gitignored)
notebooks/            Exploratory analysis
src/demandlens/       Data preparation, features, forecasts, metrics, inventory
app/                  Streamlit dashboard
scripts/              Download, preparation, evaluation
reports/              Generated metrics and figures
tests/                Unit and modelling tests
~~~

## Limitations

- The data does not include stock availability, so zero recorded sales (including trailing zeros after a product's last sale) does not prove zero unmet demand or confirm product availability.
- Cancellation and return records are excluded from the positive-demand target in this MVP; alternative treatments should be tested.
- The illustrative reorder point assumes approximately normal, independent daily demand and should not be used operationally without further validation.
- Forecast performance and any business impact must be reported from a reproducible run, not inferred from synthetic test data.

## Licence and attribution

Original code is MIT licensed (see LICENSE). Online Retail II is CC BY 4.0 and requires attribution. The dataset licence does not automatically apply to project code.
