"""Application de visualisation du projet.

Lancement : uv run streamlit run app/app.py

Chaque bloc du programme deviendra une page. Pour l'instant : bloc 1.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Rend le package `qsl` importable même s'il n'est pas installé
# (cas de Streamlit Community Cloud, qui ne fait pas forcément `uv sync`).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Streamlit ne recharge que app.py quand le code change : sans ça, Streamlit Cloud
# garde en mémoire l'ancienne version de nos modules après un push.
import qsl.data
import qsl.stats
import qsl.stylized
import qsl.volatility

for _module in (qsl.data, qsl.stats, qsl.stylized, qsl.volatility):
    importlib.reload(_module)

from qsl.data import load
from qsl.stats import (
    annualized_return,
    annualized_volatility,
    continuous_growth_rate,
    daily_volatility,
    rates_per_unit_time,
    simple_returns,
    total_return,
)
from qsl.stylized import (
    autocorrelation,
    excess_kurtosis,
    extreme_days,
    skewness,
    standardize,
    student_reference_density,
)
from qsl.volatility import ewma_volatility, ewma_weights, half_life, rolling_volatility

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

tab_prices, tab_returns, tab_rates, tab_facts, tab_vol = st.tabs([
    "Prix bruts vs ajustés", "Rendements et volatilité",
    "Rendement par unité de temps", "Faits stylisés", "Volatilité glissante et EWMA",
])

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
        "Rendement quotidien moyen": returns.mean(),
        "Rendement annualisé": annualized_return(adjusted),
        "Vol quotidienne": daily_volatility(returns),
        "Vol annualisée": annualized_volatility(returns),
    })
    st.dataframe(
        summary.style.format("{:.1%}").format("{:.3%}", subset=["Rendement quotidien moyen"]),
        width="stretch",
    )

    with st.expander("Définitions des termes du tableau"):
        st.markdown(
            "Notations : $f(t)$ = prix ajusté, $n$ = nombre de rendements quotidiens "
            "$r_1, \\dots, r_n$ sur la période choisie."
        )
        st.markdown("**Rendement quotidien** du jour $i$ :")
        st.latex(r"r_i = \frac{f(t_i)}{f(t_{i-1})} - 1")
        st.markdown("**Rendement quotidien moyen** : la moyenne arithmétique des rendements du jour.")
        st.latex(r"\bar r = \frac{1}{n}\sum_{i=1}^{n} r_i")
        st.markdown("**Rendement annualisé** (CAGR) : le rendement constant par an qui donnerait "
                    "la même richesse finale (≈ 252 jours de bourse par an).")
        st.latex(r"R_{\text{annuel}} = \left(\frac{f(t_n)}{f(t_0)}\right)^{252/n} - 1")
        st.markdown("**Volatilité quotidienne** : l'écart-type des rendements quotidiens, "
                    "c'est-à-dire l'amplitude typique d'un mouvement autour de la moyenne.")
        st.latex(r"\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}\left(r_i - \bar r\right)^2}")
        st.markdown("**Volatilité annualisée** : la volatilité quotidienne ramenée à un an. "
                    "On multiplie par $\\sqrt{252}$ car, si les rendements sont indépendants, "
                    "les variances s'additionnent.")
        st.latex(r"\sigma_{\text{annuelle}} = \sigma \times \sqrt{252}")

    st.subheader(f"{ticker} : rendements quotidiens")
    fig = go.Figure(go.Bar(x=returns.index, y=returns[ticker], marker_line_width=0))
    fig.update_yaxes(tickformat=".0%", title="Rendement du jour")
    fig.update_layout(height=350, bargap=0)
    st.plotly_chart(fig, width="stretch")
    st.caption("Remarquez les périodes agitées qui se regroupent (2020, 2022) : "
               "c'est le clustering de volatilité, qu'on étudiera juste après.")

# --- Onglet 3 : rendement par unité de temps (moyenne arithmétique vs géométrique) ---
with tab_rates:
    st.subheader(f"{ticker} : rendement par unité de temps selon la période de mesure")
    by_freq = rates_per_unit_time(adjusted[ticker])
    limit = continuous_growth_rate(adjusted[ticker])
    st.dataframe(
        by_freq.style.format("{:.2%}")
        .format("{:.0f}", subset=["Nb de périodes"])
        .format("{:.4f}", subset=["Durée d'une période (années)"]),
        width="stretch",
    )
    fig = go.Figure()
    fig.add_scatter(x=by_freq.index, y=by_freq["Moyenne arithmétique / durée"], mode="lines+markers",
                    name="Moyenne arithmétique / durée")
    fig.add_scatter(x=by_freq.index, y=by_freq["Moyenne géométrique / durée"], mode="lines+markers",
                    name="Moyenne géométrique / durée")
    fig.add_hline(y=limit, line_dash="dot", line_color="grey",
                  annotation_text=f"limite de la moyenne géométrique : ln(f(tₙ)/f(t₀)) / T = {limit:.1%}")
    fig.update_yaxes(tickformat=".0%", title="Taux par an", range=[0, 1.5 * by_freq.iloc[1, 5]])
    fig.update_xaxes(title="Période de mesure (de la plus longue à la plus courte)")
    fig.update_layout(height=380, legend={"orientation": "h", "y": -0.35})
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Chaque taux est divisé par la durée de sa période (en années) pour être comparable. "
        "Quand la période raccourcit, la moyenne géométrique / durée décroît vers le taux de croissance "
        "continu ln(f(tₙ)/f(t₀)) / T. La moyenne arithmétique / durée converge elle aussi, mais "
        "vers une valeur plus élevée d'environ σ²/2 par an (la « volatility drag »). "
        "La « période entière » sort du graphique : rendement total / nombre d'années."
    )
    proof = (Path(__file__).resolve().parents[1] / "docs" / "demonstrations"
             / "moyennes_arithmetique_geometrique_C1.pdf")
    st.download_button("Démonstration (cas C¹, PDF)", proof.read_bytes(),
                       file_name=proof.name, mime="application/pdf")


# --- Onglet 4 : faits stylisés (bloc 1, notion 1) ---
with tab_facts:
    r = simple_returns(adjusted)[ticker]

    st.subheader(f"{ticker} : les rendements suivent-ils une loi normale ?")
    observed, expected = extreme_days(r, k=4)
    c1, c2, c3 = st.columns(3)
    c1.metric("Skewness (normale : 0)", f"{skewness(r):.2f}")
    c2.metric("Kurtosis en excès (normale : 0)", f"{excess_kurtosis(r):.1f}")
    c3.metric("Jours au-delà de 4σ", f"{observed}", f"{expected:.2f} attendus si normale",
              delta_color="off")

    with st.expander("Définition : la skewness (asymétrie)"):
        st.markdown("Pour une variable aléatoire $X$ de moyenne $\\mu$ et d'écart-type $\\sigma$ :")
        st.latex(r"\gamma_1 = \mathbb{E}\left[\left(\frac{X-\mu}{\sigma}\right)^3\right]"
                 r"= \frac{\mathbb{E}\left[(X-\mu)^3\right]}{\sigma^3}")
        st.markdown("Estimée sur $n$ rendements $r_1, \\dots, r_n$ de moyenne $\\bar r$ "
                    "et d'écart-type $s$ (code : `qsl.stylized.skewness`) :")
        st.latex(r"\hat\gamma_1 = \frac{1}{n}\sum_{i=1}^{n} z_i^3"
                 r"\qquad\text{avec}\qquad z_i = \frac{r_i - \bar r}{s}")
        st.markdown(
            "- **Signe** : $\\gamma_1 < 0$ → longue queue à gauche (quelques jours très en "
            "dessous de la moyenne, la plupart un peu au-dessus) ; $\\gamma_1 > 0$ → l'inverse.\n"
            "- **Loi normale** (centrée ou décalée) : $\\gamma_1 = 0$.\n"
            "- **Invariances** : ajouter une constante à $X$ ou le multiplier par $a > 0$ ne change "
            "pas $\\gamma_1$ ; changer $X$ en $-X$ change son signe.\n"
            "- **Pourquoi le cube** : il garde le signe des écarts et amplifie les extrêmes "
            "($1^3 = 1$, $3^3 = 27$, $5^3 = 125$). La mesure dépend donc fortement de quelques jours."
        )

    st.markdown("**Distribution des rendements standardisés vs lois de référence**")
    log_y = st.toggle("Échelle logarithmique (pour voir les queues)", value=True)
    references = {  # alpha -> (libellé, couleur)
        1: ("α = 1 : rien n'existe, même pas la moyenne", "#7b1fa2"),
        2: ("α = 2 : moyenne seulement", "#e65100"),
        3: ("α = 3 : moyenne et variance", "#2e7d32"),
        4: ("α = 4 : + skewness", "#00838f"),
    }
    shown = st.multiselect(
        "Lois de Student d'exposant de queue α", options=list(references),
        default=[2, 3, 4], format_func=lambda a: references[a][0],
    )
    z = standardize(r)
    grid = np.linspace(-10, 10, 801)
    # Règle de Freedman-Diaconis : largeur de case = 2 x écart interquartile x n^(-1/3).
    fd_width = 2 * (z.quantile(0.75) - z.quantile(0.25)) * len(z) ** (-1 / 3)
    bin_width = st.select_slider(
        "Largeur des barres (en σ)", options=[0.05, 0.1, 0.15, 0.25, 0.5, 1.0], value=0.25,
        help=f"Règle de Freedman-Diaconis pour ces données : ≈ {fd_width:.2f} σ. "
             "Barres fines = plus de détail mais plus de bruit ; barres larges = l'inverse.",
    )
    n_bars = (np.floor(z / bin_width)).nunique()
    one_day = 1 / (len(z) * bin_width)  # hauteur d'une barre qui ne contient qu'un seul jour
    st.caption(f"{n_bars} barres non vides pour {len(z)} jours. Une barre d'un seul jour a une "
               f"hauteur de {one_day:.4f} : c'est le plancher visible dans les queues.")
    fig = go.Figure()
    fig.add_histogram(x=z, xbins={"start": -12, "end": 12, "size": bin_width},
                      histnorm="probability density", name="Rendements réels",
                      marker_color="#90a4ae")
    fig.add_scatter(x=grid, y=student_reference_density(z, np.inf, grid),
                    name="Loi normale (α = ∞ : tout existe)", line_color="red")
    for alpha in sorted(shown):
        label, color = references[alpha]
        fig.add_scatter(x=grid, y=student_reference_density(z, alpha, grid), name=label,
                        line={"color": color, "dash": "dash"})
    fig.update_xaxes(title="Rendement en nombre de σ", range=[-10, 10])
    if log_y:
        fig.update_yaxes(type="log", range=[-5, 0], title="Densité (échelle log)")
    else:
        fig.update_yaxes(title="Densité")
    fig.update_layout(height=480, bargap=0.05, legend={"orientation": "h", "y": -0.3})
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Chaque courbe a le même cœur que les données (même écart interquartile) ; seules "
        "les queues diffèrent. Repérez la courbe que suivent les barres grises loin du centre : "
        "son α indique quels moments ont un sens pour cette action. Les moments d'ordre p "
        "n'existent que si p < α (moyenne : p = 1, variance : 2, skewness : 3, kurtosis : 4)."
    )

    st.markdown("**Autocorrélation : le signe est imprévisible, la taille ne l'est pas**")
    acf = pd.DataFrame({"r (signe et taille)": autocorrelation(r),
                        "|r| (taille seulement)": autocorrelation(r.abs())})
    band = 2 / np.sqrt(len(r))  # seuil de significativité à 95 % pour un bruit pur
    fig = go.Figure()
    for col in acf:
        fig.add_bar(x=acf.index, y=acf[col], name=col)
    for y in (band, -band):
        fig.add_hline(y=y, line_dash="dot", line_color="grey")
    fig.update_xaxes(title="Décalage (jours)")
    fig.update_yaxes(title="Autocorrélation")
    fig.update_layout(height=350, barmode="group", legend={"orientation": "h", "y": -0.25})
    st.plotly_chart(fig, width="stretch")
    st.caption("Pointillés : zone où une autocorrélation est indiscernable du hasard. "
               "Celle de r y reste presque toujours ; celle de |r| en sort largement "
               "et décroît lentement : c'est le clustering de volatilité.")


# --- Onglet 5 : volatilité glissante et EWMA (bloc 1, notion 2) ---
with tab_vol:
    r = simple_returns(adjusted)[ticker]
    COLORS = ("#1f77b4", "#d62728")  # glissante, EWMA : mêmes couleurs dans les 2 graphiques
    st.subheader(f"{ticker} : estimer la volatilité à chaque date")

    c1, c2 = st.columns(2)
    n_window = c1.select_slider("Fenêtre glissante N (jours)", [5, 10, 21, 63, 126, 252], 63)
    lam = c2.select_slider("λ de l'EWMA", [0.80, 0.90, 0.94, 0.97, 0.99], 0.94)
    c2.caption(f"Demi-vie : {half_life(lam):.1f} jours")

    with st.expander("Définitions"):
        st.markdown("**Volatilité glissante** : moyenne des $N$ derniers carrés de rendement, "
                    "tous avec le même poids $1/N$.")
        st.latex(r"\hat\sigma_t^2 = \frac{1}{N} \sum_{i=1}^{N} r_{t-i}^2")
        st.markdown("**EWMA** (*Exponentially Weighted Moving Average*, moyenne mobile à "
                    "pondération exponentielle) : on met à jour l'estimation d'hier avec le "
                    "dernier rendement. Le poids d'un rendement est multiplié par $\\lambda$ "
                    "à chaque jour de recul.")
        st.latex(r"\hat\sigma_t^2 = \lambda \, \hat\sigma_{t-1}^2 + (1-\lambda) \, r_{t-1}^2"
                 r"\quad\Longleftrightarrow\quad"
                 r"\hat\sigma_t^2 = \sum_{i=1}^{\infty} (1-\lambda)\lambda^{i-1} \, r_{t-i}^2")
        st.markdown("La seconde forme s'obtient en remplaçant $\\hat\\sigma_{t-1}^2$ par sa "
                    "propre formule, encore et encore ; les poids somment à 1. "
                    "Demi-vie $h$ : $\\lambda^h = 1/2$, soit $h = \\ln(1/2) / \\ln\\lambda$.")
        st.markdown("Dans les deux cas, on ne retire pas la moyenne (négligeable sur un jour), "
                    "on n'utilise que le passé (jusqu'à $t-1$), et on annualise avec "
                    "$\\sqrt{252}$.")

    fig = go.Figure()
    fig.add_scatter(x=r.index, y=r.abs() * np.sqrt(252), mode="markers", name="|r| × √252",
                    marker={"size": 3, "color": "lightgrey"})
    fig.add_scatter(x=r.index, y=rolling_volatility(r, n_window),
                    name=f"Glissante, N = {n_window} j", line_color=COLORS[0])
    fig.add_scatter(x=r.index, y=ewma_volatility(r, lam), name=f"EWMA, λ = {lam}",
                    line_color=COLORS[1])
    fig.update_yaxes(tickformat=".0%", title="Volatilité annualisée", range=[0, 1.5])
    fig.update_layout(height=450, legend={"orientation": "h", "y": -0.15})
    st.plotly_chart(fig, width="stretch")
    st.caption("Zoomez sur un choc (mars 2020) : la courbe glissante reste haute pendant N "
               "jours puis chute d'un coup quand le choc sort de la fenêtre ; l'EWMA "
               "réagit vite puis décroît en douceur.")

    st.markdown("**Poids donné au rendement d'il y a i jours**")
    lags = np.arange(1, 253)
    weights = pd.DataFrame({
        f"Glissante, N = {n_window} j": np.where(lags <= n_window, 1 / n_window, 0.0),
        f"EWMA, λ = {lam}": ewma_weights(lam, len(lags)),
    }, index=lags)
    fig = go.Figure()
    for col, color in zip(weights, COLORS, strict=True):
        fig.add_scatter(x=weights.index, y=weights[col], name=col, line_shape="hv",
                        line_color=color)
    fig.update_xaxes(title="Il y a i jours")
    fig.update_yaxes(title="Poids")
    fig.update_layout(height=320, legend={"orientation": "h", "y": -0.3})
    st.plotly_chart(fig, width="stretch")
    st.caption("Les deux courbes ont une aire de 1. La glissante tombe à zéro d'un coup "
               "(effet de falaise) ; l'EWMA décroît géométriquement, d'un facteur λ par jour.")
