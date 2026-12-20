import numpy as np
import pytest
from demandlens.metrics import forecast_metrics

def test_metrics_perfect_forecast():
    result = forecast_metrics([1, 2, 3], [1, 2, 3])
    assert result["MAE"] == 0
    assert result["RMSE"] == 0
    assert result["WAPE_pct"] == 0

def test_wape_is_nan_when_actual_demand_is_all_zero():
    result = forecast_metrics([0, 0], [1, 2])
    assert np.isnan(result["WAPE_pct"])

def test_rejects_non_finite_values():
    with pytest.raises(ValueError):
        forecast_metrics([1, np.nan], [1, 2])
