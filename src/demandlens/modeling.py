from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from .features import FEATURES, make_features
from .metrics import forecast_metrics


def build_model(name: str = "hist_gradient_boosting"):
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=250, max_depth=12, min_samples_leaf=2,
            random_state=42, n_jobs=-1,
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42,
        )
    if name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise RuntimeError("Install optional XGBoost with: pip install -e '.[boost]'") from exc
        return XGBRegressor(
            n_estimators=350, max_depth=5, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.9,
            objective="reg:squarederror", random_state=42, n_jobs=4,
        )
    raise ValueError(f"Unknown model: {name}")


def _feature_row(history: list[float], date: pd.Timestamp) -> pd.DataFrame:
    values = {
        "dayofweek": date.dayofweek,
        "dayofmonth": date.day,
        "month": date.month,
        "lag_1": history[-1],
        "lag_7": history[-7],
        "lag_14": history[-14],
        "lag_28": history[-28],
        "rolling_mean_7": float(np.mean(history[-7:])),
        "rolling_mean_28": float(np.mean(history[-28:])),
        "rolling_std_7": float(np.std(history[-7:], ddof=1)),
    }
    return pd.DataFrame([values], columns=FEATURES)


def recursive_ml_forecast(
    train: pd.Series,
    horizon: int = 28,
    model_name: str = "hist_gradient_boosting",
) -> pd.Series:
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    train = train.astype(float).sort_index()
    frame = make_features(train)
    if len(frame) < 30:
        raise ValueError("At least 58 daily observations are recommended for lag-28 features.")
    model = build_model(model_name)
    model.fit(frame[FEATURES], frame["target"])
    history = train.tolist()
    dates = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    predictions = []
    for date in dates:
        row = _feature_row(history, date)
        prediction = max(0.0, float(model.predict(row)[0]))
        predictions.append(prediction)
        history.append(prediction)
    return pd.Series(predictions, index=dates, name=model_name)


def seasonal_naive_forecast(train: pd.Series, horizon: int = 28, season: int = 7) -> pd.Series:
    train = train.astype(float).sort_index()
    if horizon < 1 or season < 1:
        raise ValueError("horizon and season must be at least 1")
    if len(train) < season:
        raise ValueError(f"Need at least {season} observations for seasonal naive forecast.")
    dates = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.Series(np.resize(train.iloc[-season:].to_numpy(), horizon), index=dates, name="seasonal_naive")


def naive_forecast(train: pd.Series, horizon: int = 28) -> pd.Series:
    train = train.astype(float).sort_index()
    if train.empty or horizon < 1:
        raise ValueError("train must not be empty and horizon must be at least 1")
    dates = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.Series([float(train.iloc[-1])] * horizon, index=dates, name="naive")


def evaluate_rolling_backtest(
    series: pd.Series,
    horizon: int = 28,
    model_name: str = "hist_gradient_boosting",
    n_splits: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate sequential forecast origins without shuffling time."""
    y = series.astype(float).sort_index()
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    min_history = 58
    if len(y) <= min_history + n_splits * horizon:
        raise ValueError(
            f"Need more than {min_history + n_splits * horizon} daily observations for this backtest."
        )

    score_rows, prediction_frames = [], []
    for fold in range(n_splits):
        train_end = len(y) - (n_splits - fold) * horizon
        train = y.iloc[:train_end]
        test = y.iloc[train_end:train_end + horizon]
        forecasts = [
            naive_forecast(train, horizon),
            seasonal_naive_forecast(train, horizon),
            recursive_ml_forecast(train, horizon, model_name),
        ]
        for prediction in forecasts:
            score_rows.append({
                "fold": fold + 1,
                "model": prediction.name,
                **forecast_metrics(test.to_numpy(), prediction.to_numpy()),
            })
            prediction_frames.append(pd.DataFrame({
                "fold": fold + 1,
                "date": test.index,
                "actual": test.values,
                "forecast": prediction.values,
                "model": prediction.name,
            }))

    fold_scores = pd.DataFrame(score_rows)
    summary = (
        fold_scores.groupby("model")[["MAE", "RMSE", "WAPE_pct"]]
        .median()
        .reset_index()
    )
    summary["folds"] = n_splits
    summary = summary.sort_values("WAPE_pct", na_position="last")
    predictions = pd.concat(prediction_frames, ignore_index=True)
    return summary, predictions


def evaluate_holdout(
    series: pd.Series,
    horizon: int = 28,
    model_name: str = "hist_gradient_boosting",
    n_splits: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper for a configurable rolling-origin backtest."""
    return evaluate_rolling_backtest(series, horizon, model_name, n_splits)
