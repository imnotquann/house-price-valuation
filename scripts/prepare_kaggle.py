"""Write data/raw/train.csv in the Kaggle layout.

If you already have train.csv from Kaggle, put it in data/raw/ and skip this
script. Otherwise the same table is published on OpenML (dataset 42165) as ARFF:
https://www.openml.org/d/42165
"""
import sys
from pathlib import Path

import arff
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from valuation.config import RAW

FLOAT_IN_KAGGLE = {"LotFrontage", "MasVnrArea", "GarageYrBlt"}


def main():
    out = RAW / "train.csv"
    if out.exists():
        print(f"{out.name} already present, nothing to do")
        return
    with open(RAW / "house_prices.arff", encoding="utf-8") as f:
        raw = arff.load(f)
    df = pd.DataFrame(raw["data"], columns=[a[0] for a in raw["attributes"]])
    for name, kind in raw["attributes"]:
        if kind in ("REAL", "NUMERIC", "INTEGER"):
            df[name] = pd.to_numeric(df[name])
            if name not in FLOAT_IN_KAGGLE:
                df[name] = df[name].astype("int64")
    df.to_csv(out, index=False, na_rep="NA")
    print(f"wrote {out} {df.shape}")


if __name__ == "__main__":
    main()
