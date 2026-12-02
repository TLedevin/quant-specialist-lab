"""Vérifie que la colonne `Adj Close` de Yahoo est correctement calculée.

On recalcule nous-mêmes les prix ajustés à partir des données brutes
(prix réellement cotés, dividendes, splits) et on compare à Yahoo.

Rappel de la méthode : pour un événement à la date e,
- dividende D :    facteur = 1 - D / prix_brut(veille de e)
- split k pour 1 : facteur = 1 / k
et prix_ajusté(t) = prix_brut(t) x produit des facteurs des événements APRÈS t.
"""

from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW / f"{name}.csv", index_col=0, parse_dates=True)


def test_yahoo_adj_close_matches_our_adjustment():
    close, dividend, split = load("close"), load("dividend"), load("split")
    yahoo = load("yahoo_adj_close")

    # Facteur de chaque jour (1 = aucun événement ce jour-là).
    factors = ((1 - dividend / close.shift(1)) / split.replace(0, 1)).fillna(1.0)
    # Produit des facteurs des événements strictement postérieurs à chaque date :
    # produit cumulé lu à l'envers, puis décalé d'un jour (l'événement du jour e
    # corrige les prix AVANT e, pas celui de e).
    future_factors = factors[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    expected = close * future_factors

    relative_gap = (expected / yahoo - 1).abs().max().max()
    assert relative_gap < 1e-5, f"écart maximal avec Yahoo : {relative_gap:.2e}"
