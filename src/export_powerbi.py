"""Export des prédictions du jeu de test pour Power BI.

Produit ``reports/powerbi/powerbi_data.csv`` : une ligne par machine × jour du jeu de test,
avec la réalité, la probabilité, la décision, la catégorie de la matrice de confusion,
les variables les plus importantes et le principal facteur de risque (SHAP) de chaque ligne.
Séparateur « ; » et décimale « , » pour une ouverture directe dans Power BI / Excel en français.

Lancement : ``python -m src.export_powerbi``
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.explain import RES_DIR, _explainer, charger_artefact, valeurs_shap
from src.preprocessing import PROCESSED_DIR, ROOT

OUT_DIR = ROOT / "reports" / "powerbi"
N_VARIABLES = 8  # nombre de variables importantes exportées


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    art = charger_artefact()
    test = pd.read_csv(PROCESSED_DIR / "test.csv", parse_dates=["date"])
    cols = art["variables_numeriques"] + art["variables_categorielles"]
    X = test[cols]
    proba = art["pipeline"].predict_proba(X)[:, 1]
    alerte = (proba >= art["seuil"]).astype(int)

    # Catégorie de la matrice de confusion (lisible dans un segment Power BI)
    y = test["target"].to_numpy()
    categorie = np.select(
        [(y == 1) & (alerte == 1), (y == 0) & (alerte == 1), (y == 1) & (alerte == 0)],
        ["Vrai positif (panne anticipée)", "Faux positif (fausse alerte)", "Faux négatif (panne manquée)"],
        default="Vrai négatif")

    # Principal facteur SHAP de chaque ligne (calcul par lots pour limiter la mémoire)
    explainer = _explainer(art, X.sample(min(500, len(X)), random_state=0))
    facteurs, contributions = [], []
    for debut in range(0, len(X), 5000):
        sv, _, _, noms = valeurs_shap(art, X.iloc[debut:debut + 5000], explainer)
        idx = sv.argmax(axis=1)  # variable qui pousse le plus vers la panne
        facteurs += [noms[i] for i in idx]
        contributions += sv[np.arange(len(idx)), idx].tolist()

    importance = pd.read_csv(RES_DIR / "shap_importance.csv")
    top_vars = [v for v in importance["variable"] if v in test.columns][:N_VARIABLES]

    out = pd.DataFrame({
        "device": test["device"], "famille": test["famille"], "date": test["date"].dt.date,
        "panne_jour": test["failure"], "panne_7j_reelle": test["target"],
        "jours_avant_panne": test["days_to_failure"],
        "probabilite_panne": proba.round(5), "seuil": round(art["seuil"], 5), "alerte": alerte,
        "categorie": categorie, "facteur_principal": facteurs,
        "contribution_facteur_principal": np.round(contributions, 4),
        "modele": art["modele"],
    })
    for v in top_vars:
        out[v] = test[v]
    out.to_csv(OUT_DIR / "powerbi_data.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
    print(out.shape, out["categorie"].value_counts().to_dict())


if __name__ == "__main__":
    main()
