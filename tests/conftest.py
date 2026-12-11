import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from valuation.data import load_clean, load_kaggle
from valuation.model import PriceModel


@pytest.fixture(scope="session")
def kaggle():
    return load_kaggle()


@pytest.fixture(scope="session")
def sales():
    return load_clean()


@pytest.fixture(scope="session")
def model():
    return PriceModel.load()
