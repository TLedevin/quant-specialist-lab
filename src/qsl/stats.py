"""Étape 3 : rendements et volatilités.

Notations : f(t) = prix ajusté, n rendements quotidiens r_1..r_n sur la période.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """r_i = f(t_i) / f(t_{i-1}) - 1   (la première ligne, sans veille, est retirée)."""
    return (prices / prices.shift(1) - 1).iloc[1:]


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """l_i = ln( f(t_i) / f(t_{i-1}) )."""
    return np.log(prices / prices.shift(1)).iloc[1:]


def total_return(prices: pd.DataFrame) -> pd.Series:
    """R = f(t_n) / f(t_0) - 1 : ne dépend que du premier et du dernier prix."""
    return prices.iloc[-1] / prices.iloc[0] - 1


def annualized_return(prices: pd.DataFrame) -> pd.Series:
    """CAGR = ( f(t_n) / f(t_0) )^(252/n) - 1."""
    n = len(prices) - 1
    return (prices.iloc[-1] / prices.iloc[0]) ** (TRADING_DAYS / n) - 1


def daily_volatility(returns: pd.DataFrame) -> pd.Series:
    """sigma = sqrt( 1/(n-1) * somme (r_i - moyenne)^2 )."""
    n = len(returns)
    deviations = returns - returns.mean()
    return np.sqrt((deviations**2).sum() / (n - 1))


def annualized_volatility(returns: pd.DataFrame) -> pd.Series:
    """sigma_annuelle = sigma_jour x sqrt(252)."""
    return daily_volatility(returns) * np.sqrt(TRADING_DAYS)


FREQUENCIES = {  # libellé -> règle de découpage pandas (None = la période entière)
    "Journalier": "D",
    "Hebdomadaire": "W-FRI",
    "Mensuel": "ME",
    "Annuel": "YE",
    "Période entière": None,
}


def mean_vs_irr_by_frequency(prices: pd.Series) -> pd.DataFrame:
    """Rendement moyen (arithmétique) vs TRI (géométrique) selon la fréquence de mesure.

    Pour chaque fréquence, on découpe la période en N sous-périodes (jours, semaines...),
    avec le premier prix f(t0) comme point de départ, puis :
    - moyenne arithmétique : (1/N) x somme des rendements des sous-périodes ;
    - TRI par sous-période : (f(tn) / f(t0))^(1/N) - 1 (le taux constant équivalent).
    Les deux sont aussi annualisés en composant : (1 + x)^(N / années) - 1.

    Le TRI annualisé est le même à toutes les fréquences (c'est le CAGR) ; la moyenne
    arithmétique annualisée le dépasse et s'en rapproche quand les périodes s'allongent.
    """
    prices = prices.dropna()
    years = (len(prices) - 1) / TRADING_DAYS
    growth = prices.iloc[-1] / prices.iloc[0]
    rows = {}
    for label, rule in FREQUENCIES.items():
        if rule is None:
            ends = prices.iloc[[-1]]
        elif rule == "D":
            ends = prices.iloc[1:]
        else:
            ends = prices.resample(rule).last().dropna()
        path = pd.concat([prices.iloc[[0]], ends])
        period_returns = path.pct_change().dropna()
        n = len(period_returns)
        mean = period_returns.mean()
        irr = growth ** (1 / n) - 1
        rows[label] = {
            "Nb de périodes": n,
            "Rendement moyen par période": mean,
            "TRI par période": irr,
            "Moyenne annualisée": (1 + mean) ** (n / years) - 1,
            "TRI annualisé": (1 + irr) ** (n / years) - 1,
        }
    return pd.DataFrame(rows).T
