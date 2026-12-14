"""Volatilité glissante et EWMA."""

import numpy as np
import pandas as pd
import pytest

from qsl.volatility import ewma_volatility, ewma_weights, half_life, rolling_volatility


def test_ewma_matches_recursion():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0, 0.01, 300))
    lam = 0.9
    var = [r.iloc[0] ** 2]
    for x in r.iloc[1:]:
        var.append(lam * var[-1] + (1 - lam) * x**2)
    # sigma_t n'utilise que les rendements jusqu'à t-1, d'où le décalage d'un jour.
    expected = np.sqrt(pd.Series(var).shift(1) * 252)
    pd.testing.assert_series_equal(ewma_volatility(r, lam), expected)


def test_no_look_ahead():
    r = pd.Series(np.full(50, 0.01))
    r.iloc[30] = 0.5  # un choc le jour 30 ne doit pas apparaître avant le jour 31
    assert rolling_volatility(r, 10).iloc[30] == pytest.approx(0.01 * np.sqrt(252))
    assert rolling_volatility(r, 10).iloc[31] > 0.1


def test_weights_and_half_life():
    lam = 0.94
    assert ewma_weights(lam, 10_000).sum() == pytest.approx(1)
    h = half_life(lam)
    assert lam**h == pytest.approx(0.5)
    assert h == pytest.approx(11.2, abs=0.1)
