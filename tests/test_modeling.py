import numpy as np
import pandas as pd
from demandlens.modeling import evaluate_rolling_backtest

def test_rolling_backtest_uses_sequential_folds_and_returns_metrics():
    dates = pd.date_range("2023-01-01", periods=260, freq="D")
    values = 20 + 5 * np.sin(2 * np.pi * dates.dayofweek / 7)
    series = pd.Series(values, index=dates)
    scores, predictions = evaluate_rolling_backtest(
        series, horizon=14, model_name="hist_gradient_boosting", n_splits=3
    )
    assert set(scores["model"]) == {"naive", "seasonal_naive", "hist_gradient_boosting"}
    assert set(predictions["fold"]) == {1, 2, 3}
    assert len(predictions) == 3 * 14 * 3
    assert scores[["MAE", "RMSE"]].to_numpy().min() >= 0
