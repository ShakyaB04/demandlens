from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED = {"Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price"}


def load_workbook(path: str | Path) -> pd.DataFrame:
    """Load both sheets from the UCI Online Retail II workbook."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Workbook not found: {path}")
    frames = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    df = pd.concat(frames.values(), ignore_index=True)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected dataset columns; missing: {sorted(missing)}")
    return df


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean rows and count exclusions rather than silently discarding them.

    Positive quantities are treated as sales demand. Cancellation invoices and
    negative quantities (returns) are excluded from the demand target, not netted
    into future sales. This is a modelling choice and should be tested as an
    alternative in a more detailed study.
    """
    df = raw.copy()
    stats = {"input_rows": int(len(df))}
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    for column in ("Quantity", "Price"):
        df[column] = pd.to_numeric(df[column], errors="coerce")

    bad_date = df["InvoiceDate"].isna()
    stats["invalid_date_rows"] = int(bad_date.sum())
    df = df.loc[~bad_date].copy()

    cancelled = df["Invoice"].astype(str).str.upper().str.startswith("C")
    stats["cancellation_rows"] = int(cancelled.sum())
    df = df.loc[~cancelled].copy()

    bad_code = df["StockCode"].isna()
    stats["missing_stock_code_rows"] = int(bad_code.sum())
    df = df.loc[~bad_code].copy()

    returns = df["Quantity"].le(0) | df["Quantity"].isna()
    stats["nonpositive_or_missing_quantity_rows"] = int(returns.sum())
    df = df.loc[~returns].copy()

    bad_price = df["Price"].le(0) | df["Price"].isna()
    stats["nonpositive_or_missing_price_rows"] = int(bad_price.sum())
    df = df.loc[~bad_price].copy()

    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Quantity"] = df["Quantity"].astype(float)
    df["date"] = df["InvoiceDate"].dt.floor("D")
    stats["retained_rows"] = int(len(df))
    return df, stats


def aggregate_daily_demand(clean: pd.DataFrame, top_products: int = 20) -> pd.DataFrame:
    """Aggregate top products and align their series to a common dataset cutoff."""
    if top_products < 1:
        raise ValueError("top_products must be at least 1")
    if clean.empty:
        return pd.DataFrame(columns=["date", "StockCode", "demand"])

    totals = clean.groupby("StockCode")["Quantity"].sum().sort_values(ascending=False)
    products = totals.head(top_products).index
    selected = clean[clean["StockCode"].isin(products)]
    daily = (
        selected.groupby(["StockCode", "date"], as_index=False)["Quantity"]
        .sum()
        .rename(columns={"Quantity": "demand"})
    )
    dataset_end = pd.to_datetime(clean["date"]).max()
    output = []
    for code, group in daily.groupby("StockCode"):
        series = group.set_index("date")["demand"].sort_index()
        # Trailing zero sales are retained through the common dataset end so
        # product forecast cutoffs align. They do not prove stock availability.
        index = pd.date_range(series.index.min(), dataset_end, freq="D")
        part = series.reindex(index, fill_value=0).rename("demand").to_frame()
        part["StockCode"] = code
        part.index.name = "date"
        output.append(part.reset_index())
    if not output:
        return pd.DataFrame(columns=["date", "StockCode", "demand"])
    return pd.concat(output, ignore_index=True)[["date", "StockCode", "demand"]]
