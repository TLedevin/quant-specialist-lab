"""Chargement des données stockées dans data/raw/ (tables dates x tickers)."""

from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def load(name: str) -> pd.DataFrame:
    """Charge une table : 'close', 'dividend', 'split' ou 'yahoo_adj_close'."""
    return pd.read_csv(RAW / f"{name}.csv", index_col=0, parse_dates=True)
