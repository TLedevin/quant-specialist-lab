# quant-specialist-lab

Construction pas à pas d'une plateforme de stratégie actions systématique,
pour se préparer à un poste de Quant Specialist.

## Installation

```bash
pip install -e ".[dev]" yfinance
```

## Étape 1 : prix, ajustements, rendements et volatilités

```bash
python scripts/download_raw.py   # données brutes Yahoo -> data/raw/ (déjà fournies)
python scripts/analyze.py        # ajustement + rendements + volatilités
pytest                           # tests de l'ajustement
```

| Fichier | Rôle |
|---|---|
| `scripts/download_raw.py` | Reconstitue les prix réellement cotés, les dividendes et les splits |
| `src/qsl/adjust.py` | Ajuste les prix des dividendes et des splits |
| `src/qsl/stats.py` | Rendements simples/log, rendement total et annualisé, volatilité |
| `tests/test_adjust.py` | Vérifie l'ajustement sur des exemples calculés à la main |
