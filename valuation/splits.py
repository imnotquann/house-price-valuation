"""Time-based split shared by training, evaluation and monitoring."""
from .config import TEST_END, TRAIN_END


def split_sales(df):
    """train (to mid 2009, outliers removed) / test (H2 2009) / live (2010)"""
    train = df[(df["sale_date"] <= TRAIN_END) & ~df["is_outlier"]]
    test = df[(df["sale_date"] > TRAIN_END) & (df["sale_date"] <= TEST_END)]
    live = df[df["sale_date"] > TEST_END]
    return (part.reset_index(drop=True) for part in (train, test, live))
