from pathlib import Path
import argparse
import json
import zipfile

from demandlens.data import load_workbook, clean_transactions, aggregate_daily_demand

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-products", type=int, default=20)
    args = parser.parse_args()
    if args.top_products < 1:
        parser.error("--top-products must be at least 1")

    raw_dir = ROOT / "data" / "raw"
    archive = raw_dir / "online_retail_ii.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(raw_dir)
    candidates = list(raw_dir.rglob("*.xlsx"))
    if not candidates:
        raise SystemExit("No .xlsx workbook found. Run python scripts/download_data.py first.")

    workbook = next((p for p in candidates if p.name.lower() == "online_retail_ii.xlsx"), candidates[0])
    raw = load_workbook(workbook)
    clean, stats = clean_transactions(raw)
    daily = aggregate_daily_demand(clean, top_products=args.top_products)

    output = ROOT / "data" / "processed" / "daily_demand.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output, index=False)
    report = ROOT / "reports" / "cleaning_summary.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved {len(daily):,} daily product observations to {output}")
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
