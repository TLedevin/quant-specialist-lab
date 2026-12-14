"""Bloc 1, notion 2 : estimer une volatilité qui change dans le temps.

Les deux estimateurs n'utilisent, à la date t, que les rendements jusqu'à t-1
(pas de regard vers le futur). La moyenne est supposée nulle : sur un jour, elle est
négligeable devant r^2.
"""

import numpy as np

from qsl.stats import TRADING_DAYS


def rolling_volatility(returns, window: int = 21):
    """sigma_t^2 = (1/N) x somme des N derniers r^2, annualisée (x sqrt(252))."""
    variance = (returns**2).rolling(window).mean().shift(1)
    return np.sqrt(variance * TRADING_DAYS)


def ewma_volatility(returns, lam: float = 0.94):
    """sigma_t^2 = lam x sigma_{t-1}^2 + (1 - lam) x r_{t-1}^2, annualisée.

    Initialisée avec le premier r^2 : son poids lam^t devient vite négligeable.
    """
    variance = (returns**2).ewm(alpha=1 - lam, adjust=False).mean().shift(1)
    return np.sqrt(variance * TRADING_DAYS)


def ewma_weights(lam: float, n_lags: int) -> np.ndarray:
    """Poids w_i = (1 - lam) x lam^(i-1) du rendement d'il y a i jours, i = 1..n_lags."""
    return (1 - lam) * lam ** np.arange(n_lags)


def half_life(lam: float) -> float:
    """Délai h tel que lam^h = 1/2 : au bout de h jours, le poids est divisé par 2."""
    return np.log(0.5) / np.log(lam)
