"""Étape 2 : ajuster les prix bruts des dividendes et des splits.

Principe : on garde le prix du dernier jour tel quel, et on corrige tout
l'historique ANTÉRIEUR à chaque événement avec un facteur multiplicatif.

Pour un événement à la date e (date de détachement / date d'effet) :
- dividende D :  facteur = 1 - D / prix_brut(veille de e)
- split k pour 1 : facteur = 1 / k
(si les deux tombent le même jour, on multiplie les deux facteurs)

Le prix ajusté à la date t vaut :
    prix_ajusté(t) = prix_brut(t) x produit des facteurs des événements APRÈS t

Toutes les fonctions prennent des tables (dates x tickers) et traitent
toutes les actions d'un coup.
"""

import pandas as pd


def event_factors(close: pd.DataFrame, dividend: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    """Facteur d'ajustement de chaque jour (1 = aucun événement ce jour-là)."""
    dividend_factor = 1 - dividend / close.shift(1)  # 1 - D / prix de la veille
    split_ratio = split.replace(0, 1)                 # 0 dans les données = pas de split
    return (dividend_factor / split_ratio).fillna(1.0)


def cumulative_factors(factors: pd.DataFrame) -> pd.DataFrame:
    """Produit des facteurs des événements strictement postérieurs à chaque date.

    On lit la table à l'envers (du plus récent au plus ancien), on fait le
    produit cumulé, puis on décale d'un jour : l'événement du jour e corrige
    les prix AVANT e, pas le prix de e lui-même.
    """
    return factors[::-1].cumprod()[::-1].shift(-1).fillna(1.0)


def adjust_prices(close: pd.DataFrame, dividend: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    """Prix ajustés des dividendes et des splits (convention « total return »)."""
    return close * cumulative_factors(event_factors(close, dividend, split))
