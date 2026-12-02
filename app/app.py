"""Application de visualisation du projet.

Lancement : uv run streamlit run app/app.py

Chaque bloc du programme deviendra une page. Pour l'instant : bloc 1.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Rend le package `qsl` importable même s'il n'est pas installé
# (cas de Streamlit Community Cloud, qui ne fait pas forcément `uv sync`).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qsl.data import load
from qsl.stats import (
    annualized_return,
    annualized_volatility,
    daily_volatility,
    simple_returns,
    total_return,
)

st.set_page_config(page_title="Quant Specialist Lab", layout="wide")


@st.cache_data
def load_all() -> dict[str, pd.DataFrame]:
    return {name: load(name) for name in ["close", "dividend", "split", "yahoo_adj_close"]}


data = load_all()
tickers = list(data["close"].columns)

# --- Barre latérale : filtres communs à toutes les pages ---
st.sidebar.title("Quant Specialist Lab")
st.sidebar.caption("Bloc 1 · Comprendre les données")
ticker = st.sidebar.selectbox("Action", tickers)
first, last = data["close"].index[0].date(), data["close"].index[-1].date()
start, end = st.sidebar.slider("Période", min_value=first, max_value=last, value=(first, last))


def window(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[pd.Timestamp(start) : pd.Timestamp(end)]


close = window(data["close"])
adjusted = window(data["yahoo_adj_close"])
dividend = window(data["dividend"])
split = window(data["split"])

tab_prices, tab_returns = st.tabs(["Prix bruts vs ajustés", "Rendements et volatilité"])

# --- Onglet 1 : l'effet de l'ajustement ---
with tab_prices:
    st.subheader(f"{ticker} : prix réellement coté vs prix ajusté")
    log_scale = st.toggle("Échelle logarithmique", value=True)

    fig = go.Figure()
    fig.add_scatter(x=close.index, y=close[ticker], name="Prix réellement coté")
    fig.add_scatter(x=adjusted.index, y=adjusted[ticker], name="Prix ajusté (Adj Close)")
    for date, ratio in split[ticker][split[ticker] > 0].items():
        fig.add_vline(x=date, line_dash="dash", line_color="red")
        fig.add_annotation(x=date, y=1, yref="paper", text=f"split {ratio:g}:1",
                           showarrow=False, font_color="red", yanchor="bottom")
    fig.update_yaxes(type="log" if log_scale else "linear", title="Prix ($)")
    fig.update_layout(height=450, legend={"orientation": "h", "y": -0.15})
    st.plotly_chart(fig, width="stretch")

    divs = dividend[ticker][dividend[ticker] > 0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Rendement total, prix coté", f"{total_return(close)[ticker]:.0%}")
    c2.metric("Rendement total, prix ajusté", f"{total_return(adjusted)[ticker]:.0%}")
    c3.metric("Dividendes détachés", f"{len(divs)} (total {divs.sum():.2f} $)")

# --- Onglet 2 : rendements et volatilité ---
with tab_returns:
    returns = simple_returns(adjusted)

    st.subheader("Statistiques de la période (prix ajustés)")
    summary = pd.DataFrame({
        "Rendement total": total_return(adjusted),
        "Rendement annualisé": annualized_return(adjusted),
        "Vol quotidienne": daily_volatility(returns),
        "Vol annualisée": annualized_volatility(returns),
    })
    st.dataframe(summary.style.format("{:.1%}"), width="stretch")

    st.subheader(f"{ticker} : rendements quotidiens")
    fig = go.Figure(go.Bar(x=returns.index, y=returns[ticker], marker_line_width=0))
    fig.update_yaxes(tickformat=".0%", title="Rendement du jour")
    fig.update_layout(height=350, bargap=0)
    st.plotly_chart(fig, width="stretch")
    st.caption("Remarquez les périodes agitées qui se regroupent (2020, 2022) : "
               "c'est le clustering de volatilité, qu'on étudiera juste après.")
