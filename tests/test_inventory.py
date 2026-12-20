import pandas as pd
import pytest
from demandlens.inventory import reorder_point

def test_reorder_point_increases_with_lead_time():
    series = pd.Series([4, 5, 6, 5, 4, 6, 5] * 4, dtype=float)
    short = reorder_point(series, lead_time_days=3)
    long = reorder_point(series, lead_time_days=10)
    assert long["reorder_point"] > short["reorder_point"]

def test_rejects_invalid_service_level():
    with pytest.raises(ValueError):
        reorder_point(pd.Series([1, 2, 3]), service_level=0.93)

def test_reorder_point_handles_single_observation():
    result = reorder_point(pd.Series([5.0]), lead_time_days=2)
    assert result["daily_std"] == 0.0
    assert result["reorder_point"] == 10.0
