# Forecast evaluation protocol

## Goal
Compare simple forecasting baselines with tree-based regression using chronological validation. The intent is to test whether added model complexity improves performance on unseen future dates.

## Split strategy
The current implementation uses three sequential rolling forecast origins per product. Each fold forecasts the next horizon days using only data observed before that fold. Lag and rolling features are shifted so target-day demand is not included in its own predictors. Multi-step forecasts are recursive.

## Metrics
- **MAE:** average absolute error in units.
- **RMSE:** gives greater weight to large misses.
- **WAPE:** absolute error sum divided by actual demand sum. It is undefined when the actual sum is zero.

## Comparators
- Naive: repeats the last observed day.
- Seasonal naive: repeats the latest seven-day pattern.
- HistGradientBoostingRegressor: tree-based machine learning baseline.
- RandomForestRegressor: optional alternative.
- XGBoost: optional dependency, only include when installed.

## Reporting rules
- Keep validation dates strictly after training dates.
- Compare learned models against simple baselines.
- Report by product and horizon rather than a single pooled score.
- Inspect sparse/intermittent-demand series separately.
- Do not claim inventory savings without an explicit, tested cost and replenishment simulation.

## Limitations
This data has returns and cancellations. The MVP excludes them from the positive-demand target and treats unobserved in-window days as zero demand. It does not observe inventory availability, promotions, stock-outs, or supplier lead-time variation. The reorder-point calculation is illustrative and assumes normally distributed independent daily demand.
