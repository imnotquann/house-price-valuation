"""Module 3: raw files -> data/processed/listings_clean.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from valuation.cleaning import clean_all
from valuation.config import PROCESSED
from valuation.data import load_context, load_kaggle, load_macro


def main():
    df, log = clean_all(load_kaggle(), load_context(), load_macro())
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "listings_clean.csv", index=False)
    log.to_csv(PROCESSED / "cleaning_log.csv", index=False)
    print(f"{df.shape[0]} sales, {df.shape[1]} columns, {df['is_outlier'].sum()} flagged as outliers")


if __name__ == "__main__":
    main()
