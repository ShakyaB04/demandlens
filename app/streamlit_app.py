from pathlib import Path
from importlib.util import find_spec
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from demandlens.modeling import evaluate_holdout
from demandlens.inventory import reorder_point

st.set_page_config(page_title="DemandLens", page_icon="📈", layout="wide")
st.title("DemandLens")
st.caption("Retail demand forecasting and inventory planning from transaction history.")

data_path = ROOT / "data" / "processed" / "daily_demand.csv"
if not data_path.exists():
    st.warning("Dataset not prepared yet. Follow the README to download and process UCI Online Retail II.")
    st.stop()

data = pd.read_csv(data_path, parse_dates=["date"])
products = sorted(data["StockCode"].astype(str).unique())
with st.sidebar:
    product = st.selectbox("Product", products)
    horizon = st.selectbox("Forecast horizon (days)", [7, 14, 28], index=2)
    models = ["hist_gradient_boosting", "random_forest"]
    if find_spec("xgboost") is not None:
        models.append("xgboost")
    model = st.selectbox("ML model", models)
    lead_time = st.slider("Supplier lead time (days)", 1, 30, 7)
    service_level = st.selectbox("Illustrative service level", [0.90, 0.95, 0.975, 0.99], index=1)

series = data[data["StockCode"].astype(str) == product].set_index("date")["demand"].sort_index()
left, right = st.columns(2)
left.metric("Average recorded daily demand", f"{series.mean():.2f}")
right.metric("Observed calendar days", f"{len(series):,}")

try:
    scores, forecasts = evaluate_holdout(series, horizon=horizon, model_name=model)
    best_model = scores.iloc[0]["model"]
    st.subheader("Rolling-origin forecast comparison")
    st.dataframe(scores, use_container_width=True, hide_index=True)
    st.caption("Scores are medians across chronological folds; each model is fitted only on that fold's training window.")
    best_rows = forecasts[forecasts["model"] == best_model]
    fig = px.line(best_rows, x="date", y=["actual", "forecast"],
                  title=f"Held-out actual vs {best_model} forecast")
    st.plotly_chart(fig, use_container_width=True)
except Exception as exc:
    st.error(f"Could not evaluate this product: {exc}")

st.subheader("Illustrative inventory threshold")
try:
    history = series.iloc[:-horizon] if len(series) > horizon else series
    policy = reorder_point(history, lead_time, service_level)
    st.metric("Suggested reorder point (units)", f"{policy['reorder_point']:.1f}")
    st.write({key: round(value, 2) for key, value in policy.items()})
    st.caption("Uses a normal-demand approximation. This is an educational illustration, not an operational replenishment recommendation.")
except Exception as exc:
    st.warning(str(exc))
