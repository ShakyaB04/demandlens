import pandas as pd
from demandlens.data import clean_transactions, aggregate_daily_demand

def test_cleaning_counts_returns_and_cancellations():
    raw = pd.DataFrame({
        "Invoice": ["1", "C2", "3", "4"], "StockCode": ["A", "A", "A", None],
        "Description": ["a", "a", "a", "a"], "Quantity": [2, 1, -1, 1],
        "InvoiceDate": ["2011-01-01", "2011-01-02", "2011-01-03", "2011-01-04"],
        "Price": [3, 3, 3, 3],
    })
    clean, stats = clean_transactions(raw)
    assert len(clean) == 1
    assert stats["cancellation_rows"] == 1
    assert stats["nonpositive_or_missing_quantity_rows"] == 1
    assert stats["missing_stock_code_rows"] == 1

def test_daily_aggregation_uses_common_dataset_end_for_selected_products():
    clean = pd.DataFrame({
        "StockCode": ["A", "A", "B"],
        "date": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]),
        "Quantity": [2, 4, 5],
    })
    daily = aggregate_daily_demand(clean, top_products=2)
    a = daily[daily["StockCode"] == "A"].sort_values("date")
    assert a["demand"].tolist() == [2, 0, 4, 0, 0]
    assert a["date"].max() == pd.Timestamp("2024-01-05")
