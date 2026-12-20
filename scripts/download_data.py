from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
OUT = ROOT / "data" / "raw" / "online_retail_ii.zip"

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"Dataset archive already exists: {OUT}")
        return
    print("Downloading UCI Online Retail II (approximately 43.5 MB)...")
    urllib.request.urlretrieve(URL, OUT)
    print(f"Saved archive: {OUT}")

if __name__ == "__main__":
    main()
