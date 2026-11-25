"""Explicabilité du meilleur modèle avec SHAP.

SHAP (SHapley Additive exPlanations) attribue à chaque variable une contribution à la
prédiction : prédiction = valeur de base (moyenne) + somme des contributions. On produit :
- l'importance globale (moyenne des |valeurs SHAP|) ;
- un « summary plot » (beeswarm) : sens et intensité de l'effet de chaque variable ;
- l'explication détaillée de 3 prédictions du jeu de test (vrai positif, fausse alerte,
  panne manquée).

Les fonctions ``charger_artefact`` et ``explication_locale`` sont réutilisées par l'API.
Lancement : ``python -m src.explain``
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.preprocessing import GROUP, PROCESSED_DIR, RANDOM_STATE, ROOT, TARGET

MODEL_PATH = ROOT / "models" / "best_model.joblib"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "reports" / "results"
N_ECHANTILLON = 3000  # lignes de test utilisées pour les graphiques globaux (temps de calcul)


@lru_cache(maxsize=1)
def charger_artefact(path: str = str(MODEL_PATH)) -> dict:
    """Charge le dictionnaire sauvegardé par ``train.py`` (pipeline, seuil, variables…)."""
    return joblib.load(path)


class XGBTreeShap:
    """TreeSHAP natif d'XGBoost (``pred_contribs=True``), même algorithme que ``shap.TreeExplainer``.

    Utilisé car ``shap`` 0.49 ne sait pas lire le format de ``base_score`` des modèles
    XGBoost 3.x (erreur « could not convert string to float: '[1.5E-1]' »).
    Les valeurs sont en log-odds ; la dernière colonne renvoyée par XGBoost est la valeur de base.
    """

    def __init__(self, clf):
        self.booster = clf.get_booster()
        self.expected_value = None

    def shap_values(self, Xt):
        import xgboost as xgb
        contribs = self.booster.predict(xgb.DMatrix(np.asarray(Xt, dtype=float)), pred_contribs=True)
        self.expected_value = float(contribs[0, -1])
        return contribs[:, :-1]


def _explainer(artefact: dict, X_fond: pd.DataFrame | None = None):
    """Crée l'explainer adapté au type de modèle.

    - XGBoost : TreeSHAP natif (voir ``XGBTreeShap``) ;
    - Random Forest : ``TreeExplainer``, exact et rapide ;
    - régression logistique : ``LinearExplainer`` (nécessite un jeu de fond).
    Les valeurs SHAP sont exprimées dans l'espace des variables *transformées* par le
    préprocesseur (one-hot, log…), d'où l'utilisation de ``get_feature_names_out``.
    """
    pipe = artefact["pipeline"]
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "get_booster"):
        return XGBTreeShap(clf)
    if hasattr(clf, "feature_importances_"):
        return shap.TreeExplainer(clf)
    fond = pipe.named_steps["prep"].transform(X_fond)
    return shap.LinearExplainer(clf, fond)


def valeurs_shap(artefact: dict, X: pd.DataFrame, explainer=None):
    """Retourne (valeurs SHAP classe « panne », valeur de base, matrice transformée, noms)."""
    pipe = artefact["pipeline"]
    prep = pipe.named_steps["prep"]
    Xt = prep.transform(X)
    noms = list(prep.get_feature_names_out())
    explainer = explainer or _explainer(artefact, X)
    sv = explainer.shap_values(Xt)
    base = explainer.expected_value
    # Random Forest : une sortie par classe -> on garde la classe 1 (panne)
    if isinstance(sv, list):
        sv = sv[1]
    if np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    if np.ndim(base) > 0 and np.size(base) > 1:
        base = np.ravel(base)[1]
    return np.asarray(sv), float(np.ravel([base])[0]), Xt, noms


def explication_locale(artefact: dict, X_ligne: pd.DataFrame, top: int = 8, explainer=None) -> list[dict]:
    """Contributions SHAP des ``top`` variables les plus influentes pour UNE ligne (API)."""
    sv, _, Xt, noms = valeurs_shap(artefact, X_ligne, explainer)
    ordre = np.argsort(-np.abs(sv[0]))[:top]
    return [{"variable": noms[i], "valeur": float(Xt[0, i]), "contribution": float(sv[0, i])}
            for i in ordre]


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    art = charger_artefact()
    test = pd.read_csv(PROCESSED_DIR / "test.csv", parse_dates=["date"])
    cols = art["variables_numeriques"] + art["variables_categorielles"]
    X = test[cols]
    proba = art["pipeline"].predict_proba(X)[:, 1]
    test = test.assign(proba=proba, alerte=(proba >= art["seuil"]).astype(int))
    unite = "log-odds" if art["modele"] in ("XGBoost", "Régression logistique") else "probabilité"

    # Échantillon pour les graphiques globaux : toutes les lignes positives + négatifs tirés au hasard
    pos = test[test[TARGET] == 1]
    neg = test[test[TARGET] == 0].sample(N_ECHANTILLON - len(pos), random_state=RANDOM_STATE)
    ech = pd.concat([pos, neg])
    explainer = _explainer(art, ech[cols])
    sv, base, Xt, noms = valeurs_shap(art, ech[cols], explainer)

    # ---- Importance globale ----
    imp = pd.Series(np.abs(sv).mean(axis=0), index=noms).sort_values(ascending=False)
    imp.rename("shap_moyen_abs").to_csv(RES_DIR / "shap_importance.csv", index_label="variable")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    imp.head(15)[::-1].plot.barh(ax=ax, color="#C44E52")
    ax.set_xlabel(f"Moyenne des |valeurs SHAP| ({unite})")
    ax.set_title(f"Importance globale des variables — {art['modele']}")
    fig.tight_layout(); fig.savefig(FIG_DIR / "shap_importance_globale.png", dpi=130); plt.close(fig)

    # ---- Summary plot (beeswarm) ----
    plt.figure()
    shap.summary_plot(sv, pd.DataFrame(Xt, columns=noms), max_display=15, show=False, plot_size=(8, 6))
    plt.title(f"Summary plot SHAP — {art['modele']}")
    plt.tight_layout(); plt.savefig(FIG_DIR / "shap_summary.png", dpi=130); plt.close("all")

    # ---- Trois prédictions individuelles ----
    cas = {
        "vrai_positif": test[(test[TARGET] == 1) & (test.alerte == 1)].nlargest(1, "proba"),
        "fausse_alerte": test[(test[TARGET] == 0) & (test.alerte == 1)].nlargest(1, "proba"),
        "panne_manquee": test[(test[TARGET] == 1) & (test.alerte == 0)].nsmallest(1, "proba"),
    }
    resume = {}
    for i, (nom_cas, ligne) in enumerate(cas.items(), start=1):
        if ligne.empty:
            continue
        sv1, base1, Xt1, _ = valeurs_shap(art, ligne[cols], explainer)
        expl = shap.Explanation(values=sv1[0], base_values=base1, data=Xt1[0], feature_names=noms)
        plt.figure()
        shap.plots.waterfall(expl, max_display=10, show=False)
        r = ligne.iloc[0]
        plt.title(f"Cas {i} — {nom_cas.replace('_', ' ')} : {r[GROUP]} le {r['date'].date()}\n"
                  f"probabilité = {r['proba']:.3f} (seuil {art['seuil']:.3f})", fontsize=10)
        plt.tight_layout(); plt.savefig(FIG_DIR / f"shap_cas_{i}.png", dpi=130, bbox_inches="tight")
        plt.close("all")
        ordre = np.argsort(-np.abs(sv1[0]))[:6]
        resume[nom_cas] = {
            "device": r[GROUP], "date": str(r["date"].date()), "proba": float(r["proba"]),
            "cible": int(r[TARGET]),
            "jours_avant_panne": None if pd.isna(r["days_to_failure"]) else int(r["days_to_failure"]),
            "valeur_base": base1,
            "top_contributions": [{"variable": noms[j], "valeur": float(Xt1[0, j]),
                                   "contribution": float(sv1[0, j])} for j in ordre]}
    (RES_DIR / "shap_cas.json").write_text(json.dumps(
        {"modele": art["modele"], "unite": unite, "valeur_base": base, "cas": resume},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(imp.head(10)); print(json.dumps(resume, indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
