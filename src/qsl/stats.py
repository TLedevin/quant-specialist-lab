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
    "Période entière": None,
    "Annuel": "YE",
    "Mensuel": "ME",
    "Hebdomadaire": "W-FRI",
    "Journalier": "D",
}


def rates_per_unit_time(prices: pd.Series) -> pd.DataFrame:
    """Rendement moyen et CAGR par période, puis ramenés par unité de temps (par an).

    Pour chaque fréquence, on découpe la période (T années) en N sous-périodes, de durée
    moyenne T / N années, avec le premier prix f(t0) comme point de départ :
    - CAGR par période    : g = (f(tn) / f(t0))^(1/N) - 1
    - moyenne par période : m = (1/N) x somme des rendements des sous-périodes
    On divise ensuite par la durée d'une période : g / (T/N) et m / (T/N).

    Quand les périodes raccourcissent (N grand) :
    - g / (T/N) décroît vers ln(f(tn) / f(t0)) / T, le taux de croissance continu ;
    - m / (T/N) tend vers le rendement moyen instantané, plus élevé d'environ sigma^2 / 2.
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
        period_returns = pd.concat([prices.iloc[[0]], ends]).pct_change().dropna()
        n = len(period_returns)
        duration = years / n
        cagr = growth ** (1 / n) - 1
        mean = period_returns.mean()
        rows[label] = {
            "Nb de périodes": n,
            "Durée d'une période (années)": duration,
            "CAGR par période": cagr,
            "CAGR / durée": cagr / duration,
            "Moyenne par période": mean,
            "Moyenne / durée": mean / duration,
        }
    return pd.DataFrame(rows).T


def continuous_growth_rate(prices: pd.Series) -> float:
    """Limite de CAGR / durée quand la durée tend vers 0 : ln(f(tn) / f(t0)) / T."""
    prices = prices.dropna()
    years = (len(prices) - 1) / TRADING_DAYS
    return float(np.log(prices.iloc[-1] / prices.iloc[0]) / years)
