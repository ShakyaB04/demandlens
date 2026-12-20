from __future__ import annotations

import math

import pandas as pd


def reorder_point(
    history: pd.Series,
    lead_time_days: int = 7,
    service_level: float = 0.95,
) -> dict[str, float]:
    """Illustrative reorder point using a normal-demand approximation.

    This planning demonstration is not a guarantee. Intermittent, skewed, or
    autocorrelated demand may violate the approximation.
    """
    if lead_time_days < 1:
        raise ValueError("lead_time_days must be >= 1")
    if history.empty:
        raise ValueError("history must contain at least one observation")
    z_values = {0.90: 1.282, 0.95: 1.645, 0.975: 1.96, 0.99: 2.326}
    if service_level not in z_values:
        raise ValueError(f"service_level must be one of {tuple(z_values)}")
    daily_mean = float(history.mean())
    observed_std = history.std(ddof=1)
    daily_std = float(observed_std) if pd.notna(observed_std) else 0.0
    expected = daily_mean * lead_time_days
    safety = z_values[service_level] * daily_std * math.sqrt(lead_time_days)
    return {
        "daily_mean": daily_mean,
        "daily_std": daily_std,
        "expected_lead_time_demand": expected,
        "safety_stock": safety,
        "reorder_point": expected + safety,
    }
