from __future__ import annotations

import numpy as np


def forecast_metrics(actual, predicted) -> dict[str, float]:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("actual and predicted must have the same non-zero shape")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("actual and predicted must contain only finite values")
    error = y - p
    denominator = np.abs(y).sum()
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "WAPE_pct": float(np.abs(error).sum() / denominator * 100) if denominator > 0 else float("nan"),
    }
