from pathlib import Path
import argparse
import pandas as pd

from demandlens.modeling import evaluate_holdout

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--models", default="hist_gradient_boosting,random_forest",
                        help="Comma-separated: hist_gradient_boosting,random_forest,xgboost")
    parser.add_argument("--folds", type=int, default=3)
    args = parser.parse_args()
    if args.horizon < 1 or args.folds < 2:
        parser.error("--horizon must be >= 1 and --folds must be >= 2")
    path = ROOT / "data" / "processed" / "daily_demand.csv"
    if not path.exists():
        raise SystemExit("Prepare data first: python scripts/prepare_data.py")
    frame = pd.read_csv(path, parse_dates=["date"])
    all_scores, all_predictions = [], []
    model_names = [name.strip() for name in args.models.split(",") if name.strip()]
    for code, group in frame.groupby("StockCode"):
        series = group.set_index("date")["demand"].sort_index()
        for model_name in model_names:
            try:
                scores, predictions = evaluate_holdout(
                    series, args.horizon, model_name, n_splits=args.folds
                )
                scores.insert(0, "StockCode", code)
                predictions.insert(0, "StockCode", code)
                all_scores.append(scores)
                all_predictions.append(predictions)
            except (ValueError, RuntimeError) as exc:
                print(f"Skipping {code} / {model_name}: {exc}")
    if not all_scores:
        raise SystemExit("No products had enough history for this evaluation.")
    score = pd.concat(all_scores, ignore_index=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    score.to_csv(report_dir / "model_comparison.csv", index=False)
    predictions.to_csv(report_dir / "holdout_forecasts.csv", index=False)
    summary = score.groupby("model")[["MAE", "RMSE", "WAPE_pct"]].median().sort_values("WAPE_pct")
    print(summary.to_string())
    print(f"Detailed reports saved in {report_dir}")

if __name__ == "__main__":
    main()
