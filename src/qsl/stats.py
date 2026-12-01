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
