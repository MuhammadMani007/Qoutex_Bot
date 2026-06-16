"""
scripts/import_history.py  –  Import historic EUR/USD CSV data into SQL Server.

Usage:
    # Import all CSVs from data/historic/ (default)
    python scripts/import_history.py

    # Import a specific file
    python scripts/import_history.py --file path/to/eurusd.csv

    # Train the model immediately after import
    python scripts/import_history.py --train
"""

import sys
import os
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import config
from db import db_setup
from data_import.csv_importer import import_csv_files, import_single_csv


def main():
    parser = argparse.ArgumentParser(
        description="Import historic EUR/USD CSV data into SQL Server"
    )
    parser.add_argument(
        "--file", "-f",
        help="Path to a single CSV file (default: all CSVs in data/historic/)"
    )
    parser.add_argument(
        "--dir", "-d",
        default=config.HISTORIC_DIR,
        help=f"Directory to scan for CSVs (default: {config.HISTORIC_DIR})"
    )
    parser.add_argument(
        "--train", "-t",
        action="store_true",
        help="Train the model after import"
    )
    args = parser.parse_args()

    # Initialise DB
    db_setup.init_db()

    # Import
    if args.file:
        if not os.path.exists(args.file):
            print(f"ERROR: File not found: {args.file}")
            sys.exit(1)
        try:
            inserted, dupes = import_single_csv(args.file)
            print(f"\nImported {inserted} candles ({dupes} duplicates).")
        except Exception as exc:
            print(f"ERROR: Failed to import {args.file}: {exc}")
            sys.exit(1)
    else:
        result = import_csv_files(directory=args.dir)
        if result["files"] == 0:
            print(f"\nTip: place your CSV files in:  {config.HISTORIC_DIR}")
            sys.exit(0)

    total = db_setup.get_candle_count(config.DISPLAY_SYMBOL, config.TIMEFRAME)
    print(f"\nTotal candles in DB: {total}")

    # Optional training
    if args.train:
        if total < config.MIN_CANDLES_TO_TRAIN:
            print(
                f"\nNeed at least {config.MIN_CANDLES_TO_TRAIN} candles to train "
                f"(have {total}). Import more data first."
            )
        else:
            print("\nTraining model...")
            from model.train import train_model
            metrics = train_model()
            if metrics:
                print(f"\nModel trained! Accuracy: {metrics['test_accuracy']:.4f}")


if __name__ == "__main__":
    main()