"""Tests de l'ajustement : d'abord sur des exemples calculés à la main."""

import pandas as pd
import pytest

from qsl.adjust import adjust_prices
from qsl.stats import simple_returns

DATES = pd.bdate_range("2024-01-01", periods=4)


def frame(values):
    return pd.DataFrame({"X": values}, index=DATES)


def test_dividend_gives_zero_return():
    # Veille du détachement : 100. Jour du détachement : 98 (dividende de 2).
    close = frame([100.0, 100.0, 98.0, 98.0])
    dividend = frame([0.0, 0.0, 2.0, 0.0])
    split = frame([0.0, 0.0, 0.0, 0.0])

    adjusted = adjust_prices(close, dividend, split)

    # Les prix avant le détachement sont multipliés par 1 - 2/100 = 0,98...
    assert adjusted["X"].tolist() == pytest.approx([98.0, 98.0, 98.0, 98.0])
    # ... donc l'actionnaire n'a ni gagné ni perdu.
    assert simple_returns(adjusted)["X"].tolist() == pytest.approx([0.0, 0.0, 0.0])


def test_split_gives_zero_return():
    # Split 4 pour 1 : le prix coté passe de 400 à 100.
    close = frame([400.0, 400.0, 100.0, 100.0])
    dividend = frame([0.0, 0.0, 0.0, 0.0])
    split = frame([0.0, 0.0, 4.0, 0.0])

    adjusted = adjust_prices(close, dividend, split)

    assert adjusted["X"].tolist() == pytest.approx([100.0, 100.0, 100.0, 100.0])


def test_last_price_is_unchanged():
    close = frame([50.0, 51.0, 49.0, 52.0])
    dividend = frame([0.0, 1.0, 0.0, 0.0])
    split = frame([0.0, 0.0, 2.0, 0.0])

    assert adjust_prices(close, dividend, split)["X"].iloc[-1] == 52.0
