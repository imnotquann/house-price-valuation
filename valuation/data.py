"""Loading helpers."""
import pandas as pd

from .config import PROCESSED, RAW


def load_kaggle(path=None):
    # "None" is a real category in MasVnrType, so pandas must not read it as missing
    return pd.read_csv(path or RAW / "train.csv", keep_default_na=False, na_values=["NA", ""])


def load_context():
    return pd.read_csv(RAW / "listing_context.csv")


def load_macro():
    return pd.read_csv(RAW / "macro_monthly.csv")


def load_clean():
    return pd.read_csv(
        PROCESSED / "listings_clean.csv",
        parse_dates=["list_date", "sale_date"],
        keep_default_na=False,
        na_values=[""],
    )
