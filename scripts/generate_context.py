"""Module 1: build the synthetic listing feed, macro table and defect log."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from valuation.config import RAW
from valuation.data import load_kaggle
from valuation.synthetic import add_entry_errors, build_context


def main():
    ctx, macro = build_context(load_kaggle())
    dirty, defects = add_entry_errors(ctx)
    dirty.to_csv(RAW / "listing_context.csv", index=False)
    macro.to_csv(RAW / "macro_monthly.csv", index=False)
    defects.to_csv(RAW / "defect_log.csv", index=False)
    print(f"listing feed {dirty.shape}, macro {macro.shape}, {len(defects)} defects logged")


if __name__ == "__main__":
    main()
