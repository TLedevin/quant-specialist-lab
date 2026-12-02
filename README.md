# quant-specialist-lab

Construction pas à pas d'une plateforme de stratégie actions systématique,
pour se préparer à un poste de Quant Specialist.

## Installation

```bash
uv sync
```

## Application de visualisation

```bash
uv run streamlit run app/app.py   # puis ouvrir http://localhost:8501
```

## Étape 1 : prix, ajustements, rendements et volatilités

```bash
uv run scripts/download_raw.py   # données Yahoo -> data/raw/ (déjà fournies)
uv run scripts/analyze.py        # rendements et volatilités sur Adj Close
uv run pytest                    # vérifie que Adj Close de Yahoo est juste
```

| Fichier | Rôle |
|---|---|
| `scripts/download_raw.py` | Récupère les prix réellement cotés, les dividendes, les splits et `Adj Close` |
| `scripts/analyze.py` | Rendements et volatilités sur `Adj Close` |
| `src/qsl/stats.py` | Rendements simples/log, rendement total et annualisé, volatilité |
| `tests/test_yahoo_adj_close.py` | Recalcule l'ajustement à partir des données brutes et le compare à `Adj Close` |
| `src/qsl/data.py` | Chargement des tables de `data/raw/` |
| `app/app.py` | Application Streamlit : une page par bloc du programme |
| `src/qsl/stylized.py` | Bloc 1 · faits stylisés : skewness, kurtosis, jours extrêmes, autocorrélation |
| `tests/test_stylized.py` | Vérifie ces mesures sur une loi normale et une loi de Student simulées |
