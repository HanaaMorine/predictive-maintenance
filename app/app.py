"""Application Streamlit : interface de prédiction de pannes.

L'application n'embarque pas le modèle : elle appelle l'API FastAPI (``/predict``), ce qui
sépare l'interface de la logique de prédiction (une seule source de vérité : l'API).

Lancement (l'API doit tourner) :
    uvicorn api.main:app --reload
    streamlit run app/app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
METRICS = ["metric1", "metric2", "metric3", "metric4", "metric5", "metric6", "metric7", "metric9"]
API_URL_DEFAUT = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Maintenance prédictive", page_icon="🛠️", layout="wide")
st.title("🛠️ Maintenance prédictive — risque de panne à 7 jours")

# ---------------------------------------------------------------- Barre latérale : API
api_url = st.sidebar.text_input("URL de l'API", API_URL_DEFAUT)
try:
    sante = requests.get(f"{api_url}/health", timeout=3).json()
    if sante.get("modele_charge"):
        st.sidebar.success(f"API connectée — modèle : {sante['modele']} (seuil {sante['seuil']:.3f})")
    else:
        st.sidebar.warning("API connectée mais aucun modèle chargé.")
except requests.RequestException:
    sante = None
    st.sidebar.error("API injoignable. Lancez : `uvicorn api.main:app --reload`")


@st.cache_data
def charger_test() -> pd.DataFrame | None:
    """Jeu de test (machines jamais vues à l'entraînement) pour rejouer des cas réels."""
    if not TEST_PATH.exists():
        return None
    return pd.read_csv(TEST_PATH, parse_dates=["date"])


# ---------------------------------------------------------------- Saisie des observations
mode = st.radio("Source des données", ["Machine du jeu de test", "Saisie manuelle (1 jour)"], horizontal=True)
device, observations, verite = None, [], None

if mode == "Machine du jeu de test":
    test = charger_test()
    if test is None:
        st.info("Jeu de test absent : lancez `python -m src.preprocessing`.")
        st.stop()
    # Machines en panne proposées en premier pour faciliter la démonstration
    pannes = sorted(test.loc[test.failure == 1, "device"].unique())
    autres = sorted(set(test["device"]) - set(pannes))
    device = st.selectbox("Machine (les machines ayant eu une panne sont listées en premier)", pannes + autres)
    hist = test[test.device == device].sort_values("date")
    date_cible = st.select_slider("Date de la prédiction", options=list(hist["date"].dt.date),
                                  value=hist["date"].dt.date.iloc[-1])
    # On envoie les 7 derniers jours jusqu'à la date choisie (historique utilisé par le modèle)
    fen = hist[(hist.date.dt.date <= date_cible)].tail(7)
    observations = [{"date": str(r.date.date()), **{m: float(getattr(r, m)) for m in METRICS}}
                    for r in fen.itertuples()]
    verite = fen.iloc[-1]
    with st.expander("Observations envoyées à l'API"):
        st.dataframe(fen[["date"] + METRICS], hide_index=True)
else:
    device = st.text_input("Identifiant machine", "S1F0TEST")
    date_saisie = st.date_input("Date", pd.Timestamp("2015-05-01"))
    cols = st.columns(4)
    defauts = {"metric1": 120_000_000, "metric5": 12, "metric6": 250_000}
    valeurs = {m: cols[i % 4].number_input(m, min_value=0.0, value=float(defauts.get(m, 0)))
               for i, m in enumerate(METRICS)}
    observations = [{"date": str(date_saisie), **valeurs}]

# ---------------------------------------------------------------- Appel de l'API
if st.button("Prédire", type="primary", disabled=sante is None):
    try:
        r = requests.post(f"{api_url}/predict", json={"device": device, "observations": observations}, timeout=30)
    except requests.RequestException as e:
        st.error(f"Erreur de connexion à l'API : {e}")
        st.stop()
    if r.status_code != 200:
        st.error(f"Erreur {r.status_code} : {r.text}")
        st.stop()
    res = r.json()

    c1, c2, c3 = st.columns(3)
    c1.metric("Probabilité de panne (≤ 7 jours)", f"{res['probabilite_panne']:.1%}")
    c2.metric("Seuil d'alerte", f"{res['seuil']:.1%}")
    if res["alerte"]:
        c3.error("🚨 ALERTE : planifier une inspection")
    else:
        c3.success("✅ Pas d'alerte")
    if verite is not None:
        if verite["target"] == 1:
            st.caption(f"Réalité : panne survenue {int(verite['days_to_failure'])} jour(s) après cette date.")
        else:
            st.caption("Réalité : pas de panne dans les 7 jours suivant cette date.")

    # ---- Explication SHAP ----
    st.subheader("Pourquoi cette prédiction ? (contributions SHAP)")
    st.write("Barres rouges : variables qui **augmentent** le risque ; barres bleues : qui le **diminuent**. "
             "Les contributions s'additionnent (en log-odds) à partir du risque moyen.")
    ex = pd.DataFrame(res["explication"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(ex) + 1))
    ax.barh(ex["variable"], ex["contribution"],
            color=["#C44E52" if v > 0 else "#4C72B0" for v in ex["contribution"]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Contribution SHAP")
    fig.tight_layout()
    st.pyplot(fig)
    st.dataframe(pd.DataFrame(res["explication"]), hide_index=True)
