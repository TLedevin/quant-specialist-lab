"""Applique l'ajustement aux données réelles et calcule rendements et volatilités.

Usage : python scripts/analyze.py
"""

from pathlib import Path

import pandas as pd

from qsl.adjust import adjust_prices
from qsl.stats import (
    annualized_return,
    annualized_volatility,
    daily_volatility,
    simple_returns,
    total_return,
)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW / f"{name}.csv", index_col=0, parse_dates=True)


def main() -> None:
    close, dividend, split = load("close"), load("dividend"), load("split")
    yahoo = load("yahoo_adj_close")

    adjusted = adjust_prices(close, dividend, split)

    # 1. Vérification : notre ajustement doit coïncider avec celui de Yahoo.
    max_gap = ((adjusted / yahoo - 1).abs().max() * 100).round(4)
    print("Écart maximal avec le prix ajusté de Yahoo (%) :")
    print(max_gap.to_string(), "\n")

    # 2. Ce que l'ajustement change : rendement brut vs ajusté.
    raw_r, adj_r = simple_returns(close), simple_returns(adjusted)
    print("Pire jour, prix bruts vs ajustés :")
    print(pd.DataFrame({
        "date (brut)": raw_r.idxmin().dt.date,
        "pire jour brut": raw_r.min().map("{:.1%}".format),
        "pire jour ajusté": adj_r.min().map("{:.1%}".format),
    }).to_string(), "\n")

    # 3. Les statistiques de la période.
    summary = pd.DataFrame({
        "rendement total (brut)": total_return(close),
        "rendement total (ajusté)": total_return(adjusted),
        "rendement annualisé": annualized_return(adjusted),
        "vol quotidienne": daily_volatility(adj_r),
        "vol annualisée": annualized_volatility(adj_r),
    })
    print(f"Période : {adjusted.index[0].date()} -> {adjusted.index[-1].date()}")
    print(summary.map("{:.1%}".format).to_string())


if __name__ == "__main__":
    main()
