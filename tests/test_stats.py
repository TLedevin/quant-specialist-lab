"""Moyenne arithmétique vs TRI selon la fréquence."""

import numpy as np
import pandas as pd
import pytest

from qsl.stats import mean_vs_irr_by_frequency


def test_mean_converges_to_irr_and_irr_is_invariant():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", periods=2520)
    prices = pd.Series(100 * np.cumprod(1 + rng.normal(0.0005, 0.015, 2520)), index=dates)

    table = mean_vs_irr_by_frequency(prices)

    # Le TRI annualisé (= CAGR) ne dépend pas de la fréquence de mesure.
    assert table["TRI annualisé"].max() - table["TRI annualisé"].min() < 1e-9
    # La moyenne arithmétique est toujours au moins égale au TRI...
    assert (table["Moyenne annualisée"] >= table["TRI annualisé"] - 1e-12).all()
    # ... et sur une seule période, les deux sont égaux au rendement total.
    whole = table.loc["Période entière"]
    total = prices.iloc[-1] / prices.iloc[0] - 1
    assert whole["Rendement moyen par période"] == pytest.approx(total)
    assert whole["TRI par période"] == pytest.approx(total)
