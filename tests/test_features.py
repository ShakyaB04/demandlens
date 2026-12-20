import pandas as pd
from demandlens.features import make_features

def test_features_use_prior_values_only():
    idx = pd.date_range("2024-01-01", periods=80, freq="D")
    series = pd.Series(range(80), index=idx, dtype=float)
    frame = make_features(series)
    target_date = idx[40]
    assert frame.loc[target_date, "lag_1"] == 39
    assert frame.loc[target_date, "target"] == 40
