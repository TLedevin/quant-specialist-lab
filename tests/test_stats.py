"""Moyennes arithmétique et géométrique ramenées par unité de temps."""

import numpy as np
import pandas as pd
import pytest

from qsl.stats import continuous_growth_rate, rates_per_unit_time


def test_rates_per_unit_time_converge():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", periods=2520)
    prices = pd.Series(100 * np.cumprod(1 + rng.normal(0.0005, 0.015, 2520)), index=dates)

    table = rates_per_unit_time(prices)
    geo_rate = table["Moyenne géométrique / durée"]

    # Plus les périodes sont courtes, plus la moyenne géométrique / durée baisse...
    assert geo_rate.is_monotonic_decreasing
    # ... vers le taux de croissance continu ln(f(tn) / f(t0)) / T.
    assert geo_rate["Journalier"] == pytest.approx(continuous_growth_rate(prices), abs=1e-3)
    # La moyenne arithmétique reste au-dessus, d'environ sigma^2 / 2 par an.
    gap = table.loc["Journalier", "Moyenne arithmétique / durée"] - geo_rate["Journalier"]
    assert gap == pytest.approx(0.015**2 / 2 * 252, abs=0.01)
    # Sur une seule période, les deux moyennes sont égales au rendement total.
    total = prices.iloc[-1] / prices.iloc[0] - 1
    assert table.loc["Période entière", "Moyenne géométrique par période"] == pytest.approx(total)
    assert table.loc["Période entière", "Moyenne arithmétique par période"] == pytest.approx(total)
