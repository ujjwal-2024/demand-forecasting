"""Prepare the Kaggle "Store Item Demand Forecasting Challenge" data for this project.

Option A (manual):   python -m src.prepare_kaggle --csv path/to/train.csv
Option B (CLI):      python -m src.prepare_kaggle --download      (needs the kaggle package + API token)

It keeps the first N stores and M items (default 3 x 10) so training stays fast, writes
data/raw/sales.csv, and creates a matching data/raw/stock.csv.
WARNING: this overwrites data/raw/sales.csv and data/raw/stock.csv.
"""
import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

from src.data_gen import generate_stock

RAW_DIR = Path("data/raw")
EXTERNAL_DIR = Path("data/external")
COMPETITION = "demand-forecasting-kernels-only"  # Store Item Demand Forecasting Challenge
REQUIRED = {"date", "store", "item", "sales"}


def download_train_csv() -> Path:
    if shutil.which("kaggle") is None:
        raise SystemExit(
            "Kaggle CLI not found. Either:\n"
            "  1) pip install kaggle, create an API token at kaggle.com > Settings > API,\n"
            "     put kaggle.json in ~/.kaggle/, accept the competition rules on the website, retry; or\n"
            "  2) download train.csv manually from the competition's Data tab and use --csv."
        )
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(EXTERNAL_DIR)], check=True)
    for z in EXTERNAL_DIR.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(EXTERNAL_DIR)
    matches = list(EXTERNAL_DIR.rglob("train.csv"))
    if not matches:
        raise SystemExit("train.csv not found after download.")
    return matches[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="path to Kaggle train.csv")
    ap.add_argument("--download", action="store_true", help="download with the Kaggle CLI")
    ap.add_argument("--stores", type=int, default=3, help="keep the first N stores (default 3)")
    ap.add_argument("--items", type=int, default=10, help="keep the first M items (default 10)")
    args = ap.parse_args()

    if args.download:
        csv_path = download_train_csv()
    elif args.csv:
        csv_path = Path(args.csv)
    else:
        raise SystemExit("Give --csv path/to/train.csv or --download")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = REQUIRED - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns {sorted(missing)}. Expected: {sorted(REQUIRED)}")

    stores = sorted(df["store"].unique())[: args.stores]
    items = sorted(df["item"].unique())[: args.items]
    df = df[df["store"].isin(stores) & df["item"].isin(items)][["date", "store", "item", "sales"]]
    df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DIR / "sales.csv", index=False)
    stock = generate_stock(df.assign(sales=df["sales"].clip(lower=0)))
    stock.to_csv(RAW_DIR / "stock.csv", index=False)

    print(f"Kept {len(stores)} stores x {len(items)} items = {len(df):,} rows "
          f"({df['date'].min()} to {df['date'].max()})")
    print(f"Saved {RAW_DIR / 'sales.csv'} and {RAW_DIR / 'stock.csv'} ({len(stock)} series)")
    print("Next: python -m src.train")


if __name__ == "__main__":
    main()
