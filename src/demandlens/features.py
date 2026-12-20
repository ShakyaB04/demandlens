from __future__ import annotations

import pandas as pd

LAGS = (1, 7, 14, 28)
FEATURES = [
    "dayofweek", "dayofmonth", "month",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28", "rolling_std_7",
]


def make_features(series: pd.Series) -> pd.DataFrame:
    """Create one-step-ahead features using strictly prior observations."""
    y = series.astype(float).sort_index()
    frame = pd.DataFrame(index=y.index)
    frame["dayofweek"] = y.index.dayofweek
    frame["dayofmonth"] = y.index.day
    frame["month"] = y.index.month
    for lag in LAGS:
        frame[f"lag_{lag}"] = y.shift(lag)
    prior = y.shift(1)
    frame["rolling_mean_7"] = prior.rolling(7, min_periods=7).mean()
    frame["rolling_mean_28"] = prior.rolling(28, min_periods=28).mean()
    frame["rolling_std_7"] = prior.rolling(7, min_periods=7).std()
    frame["target"] = y
    return frame.dropna()
