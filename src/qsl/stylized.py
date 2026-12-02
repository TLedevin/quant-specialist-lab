"""Bloc 1, notion 1 : les faits stylisés des rendements.

Trois mesures pour comparer les rendements réels à une loi normale :
- la skewness (asymétrie) et la kurtosis (épaisseur des queues) ;
- le nombre de jours extrêmes, observé vs attendu sous une loi normale ;
- l'autocorrélation, de r (prévisibilité du signe) et de |r| (clusters de volatilité).

Toutes les fonctions acceptent une Series (une action) ou un DataFrame
(une colonne par action, calcul colonne par colonne).
"""

import numpy as np
import pandas as pd
from scipy import stats


def standardize(returns):
    """z = (r - moyenne) / écart-type : le rendement exprimé en « nombre de sigmas »."""
    return (returns - returns.mean()) / returns.std()


def skewness(returns):
    """Asymétrie = moyenne(z^3). 0 pour une loi normale ;
    négative si les grosses baisses sont plus violentes que les grosses hausses."""
    return (standardize(returns) ** 3).mean()


def excess_kurtosis(returns):
    """Kurtosis en excès = moyenne(z^4) - 3. 0 pour une loi normale ;
    positive si les extrêmes sont plus fréquents (queues épaisses)."""
    return (standardize(returns) ** 4).mean() - 3


def extreme_days(returns, k: float = 4.0):
    """Nombre de jours où |z| > k, et nombre attendu si les rendements étaient normaux.

    Sous une loi normale, P(|z| > k) = 2 x P(z > k), d'où attendu = n x 2 x P(z > k).
    """
    observed = (standardize(returns).abs() > k).sum()
    expected = returns.count() * 2 * stats.norm.sf(k)
    return observed, expected


def student_reference_density(z: pd.Series, alpha: float, grid: np.ndarray) -> np.ndarray:
    """Densité d'une loi de Student d'exposant de queue alpha (= ses degrés de liberté),
    mise à l'échelle des données z, évaluée sur `grid`.

    On ne peut pas caler l'échelle sur l'écart-type : pour alpha <= 2, la variance
    de la loi est infinie. On cale donc sur l'écart interquartile (Q3 - Q1), qui
    existe pour toutes les lois : la courbe a la même « largeur de cœur » que les
    données, et seules ses queues diffèrent.
    """
    data_iqr = z.quantile(0.75) - z.quantile(0.25)
    student_iqr = stats.t.ppf(0.75, alpha) - stats.t.ppf(0.25, alpha)
    scale = data_iqr / student_iqr
    return stats.t.pdf(grid / scale, alpha) / scale


def autocorrelation(series: pd.Series, max_lag: int = 60) -> pd.Series:
    """Corrélation entre la série et elle-même décalée de 1, 2, ..., max_lag jours.

    Proche de 0 : aujourd'hui ne dit rien de demain.
    Positive : une valeur élevée aujourd'hui annonce une valeur élevée plus tard.
    """
    lags = np.arange(1, max_lag + 1)
    return pd.Series([series.autocorr(lag) for lag in lags], index=lags, name="autocorr")
