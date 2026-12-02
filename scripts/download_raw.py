"""Étape 1 : constituer un jeu de données BRUTES à partir de Yahoo Finance.

Ce qu'on veut : ce qu'une bourse publierait réellement, c'est-à-dire
- le prix de clôture tel qu'il a été coté ce jour-là ;
- les dividendes (montant par action, à la date de détachement) ;
- les splits (ratio, à la date d'effet).

Le piège : chez Yahoo, la colonne `Close` est DÉJÀ ajustée des splits (pas des
dividendes), et les dividendes sont aussi exprimés « après splits ».
On reconstruit donc les vrais prix cotés en annulant l'ajustement des splits :

    prix_brut(t) = Close(t) x produit des ratios de split survenus APRÈS t

Exemple NVDA : split 10 pour 1 le 10/06/2024. Le 07/06/2024, Yahoo affiche
120,89 $ alors que l'action cotait réellement 1 208,88 $.

Usage : uv run scripts/download_raw.py
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

TICKERS = ["AAPL", "NVDA", "XOM", "JPM"]
START, END = "2015-01-01", "2026-12-01"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


def raw_history(ticker: str) -> pd.DataFrame:
    h = yf.Ticker(ticker).history(start=START, end=END, auto_adjust=False, actions=True)
    h.index = h.index.tz_localize(None).normalize()  # dates simples, sans fuseau horaire

    splits = h["Stock Splits"].replace(0.0, 1.0)  # 1 = pas de split ce jour-là
    # Produit des ratios des splits strictement postérieurs à chaque date.
    future_splits = splits[::-1].cumprod()[::-1].shift(-1).fillna(1.0)

    return pd.DataFrame({
        "close": h["Close"] * future_splits,          # prix réellement coté
        "dividend": h["Dividends"] * future_splits,   # dividende réellement versé par action
        "split": h["Stock Splits"],                   # 0 = rien, 4 = split 4 pour 1
        "yahoo_adj_close": h["Adj Close"],            # gardé uniquement pour vérifier notre travail
    })


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {t: raw_history(t) for t in TICKERS}
    for col in ["close", "dividend", "split", "yahoo_adj_close"]:
        table = pd.DataFrame({t: f[col] for t, f in frames.items()})
        table.to_csv(OUT / f"{col}.csv", float_format="%.6f")
        print(f"{col:16s} -> {OUT / f'{col}.csv'}  {table.shape}")


if __name__ == "__main__":
    main()
