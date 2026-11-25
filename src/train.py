"""Entraînement, comparaison et sélection des modèles de prédiction de panne.

Modèles comparés :
- ``Dummy`` : prédit au hasard selon la fréquence des classes (plancher de référence) ;
- ``Régression logistique`` : baseline linéaire, simple et interprétable ;
- ``Random Forest`` : ensemble d'arbres robuste, capte les non-linéarités ;
- ``XGBoost`` : gradient boosting, souvent le plus performant sur données tabulaires.

Principes :
- toutes les transformations sont dans des ``Pipeline`` -> ajustées sur les plis
  d'entraînement uniquement, y compris pendant la validation croisée ;
- validation croisée **groupée par machine** (``StratifiedGroupKFold``) ;
- déséquilibre géré par pondération des classes (``class_weight`` / ``scale_pos_weight``),
  appliquée uniquement à l'entraînement ;
- hyperparamètres optimisés sur la PR-AUC (average precision) ;
- seuil de décision choisi sur les prédictions *hors pli* du train (jamais sur le test) ;
- le jeu de test n'est utilisé qu'une fois, pour l'évaluation finale.

Lancement : ``python -m src.train``
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
                             f1_score, fbeta_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocessing import (GROUP, HORIZON, RANDOM_STATE, ROOT, TARGET, feature_columns,
                               make_preprocessor, prepare_datasets)

MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "reports" / "results"
N_SPLITS_CV = 4      # 4 plis : chaque pli de validation garde ~20 machines en panne
BETA = 2             # F2 : le rappel compte « deux fois plus » que la précision
COUT_RATIOS = [5, 10, 20]  # hypothèses de coût panne manquée / fausse alerte (analyse de sensibilité)

COULEURS = {"Dummy": "#8C8C8C", "Régression logistique": "#4C72B0",
            "Random Forest": "#55A868", "XGBoost": "#C44E52"}


# --------------------------------------------------------------------------------------
# Définition des modèles et des espaces de recherche
# --------------------------------------------------------------------------------------
def definir_modeles(num, cat, ratio_desequilibre: float):
    """Retourne {nom: (pipeline, espace d'hyperparamètres, n_iter)}."""
    modeles = {
        "Dummy": (
            Pipeline([("prep", make_preprocessor(num, cat, scale=False)),
                      ("clf", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE))]),
            None, 0),
        "Régression logistique": (
            Pipeline([("prep", make_preprocessor(num, cat, scale=True)),
                      ("clf", LogisticRegression(class_weight="balanced", max_iter=3000,
                                                 random_state=RANDOM_STATE))]),
            # C : inverse de la force de régularisation (petite valeur = modèle plus simple)
            {"clf__C": loguniform(1e-3, 1e1)}, 10),
        "Random Forest": (
            Pipeline([("prep", make_preprocessor(num, cat, scale=False)),
                      ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                     n_jobs=-1, random_state=RANDOM_STATE))]),
            {"clf__max_depth": [6, 10, 14, None],
             "clf__min_samples_leaf": randint(5, 80),
             "clf__max_features": ["sqrt", 0.3, 0.5],
             # sous-échantillonnage par arbre : accélère et diversifie les arbres
             "clf__max_samples": [0.3, 0.5, 0.8]}, 12),
        "XGBoost": (
            Pipeline([("prep", make_preprocessor(num, cat, scale=False)),
                      ("clf", XGBClassifier(n_estimators=300, tree_method="hist", eval_metric="aucpr",
                                            n_jobs=-1, random_state=RANDOM_STATE))]),
            {"clf__max_depth": randint(2, 7),
             "clf__learning_rate": loguniform(0.01, 0.2),
             "clf__min_child_weight": randint(1, 20),
             "clf__subsample": uniform(0.6, 0.4),
             "clf__colsample_bytree": uniform(0.5, 0.5),
             "clf__reg_lambda": loguniform(0.1, 20),
             # poids de la classe positive : du ratio complet (~175) à sa racine (~13)
             "clf__scale_pos_weight": [1, np.sqrt(ratio_desequilibre), ratio_desequilibre / 4,
                                       ratio_desequilibre]}, 25),
    }
    return modeles


# --------------------------------------------------------------------------------------
# Métriques
# --------------------------------------------------------------------------------------
def metriques(y, proba, seuil):
    pred = (proba >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"seuil": float(seuil),
            "precision": precision_score(y, pred, zero_division=0),
            "rappel": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "f2": fbeta_score(y, pred, beta=BETA, zero_division=0),
            "pr_auc": average_precision_score(y, proba),
            "roc_auc": roc_auc_score(y, proba),
            "vp": int(tp), "fp": int(fp), "fn": int(fn), "vn": int(tn)}


def choisir_seuil(y, proba):
    """Seuil maximisant le F2 sur des prédictions hors pli (train uniquement)."""
    prec, rec, seuils = precision_recall_curve(y, proba)
    f2 = (1 + BETA**2) * prec * rec / np.clip(BETA**2 * prec + rec, 1e-12, None)
    i = int(np.nanargmax(f2[:-1]))  # le dernier point n'a pas de seuil associé
    return float(seuils[i])


def detection_evenements(df_eval: pd.DataFrame, pred_col: str) -> dict:
    """Évaluation « métier » au niveau de la panne (et non de la ligne).

    Une panne est considérée comme anticipée si au moins une alerte a été émise sur la
    machine dans les ``HORIZON`` jours qui la précèdent (jour J inclus). On mesure aussi
    l'avance de la première alerte.
    """
    pannes = df_eval[df_eval["failure"] == 1]
    detectees, avances = 0, []
    for dev, d_panne in zip(pannes[GROUP], pannes["date"]):
        fen = df_eval[(df_eval[GROUP] == dev) & (df_eval["date"] <= d_panne)
                      & (df_eval["date"] > d_panne - pd.Timedelta(days=HORIZON))]
        alertes = fen[fen[pred_col] == 1]
        if len(alertes):
            detectees += 1
            avances.append(int((d_panne - alertes["date"].min()).days))
    sains = df_eval[df_eval[TARGET] == 0]
    return {"pannes": int(len(pannes)), "pannes_anticipees": detectees,
            "taux_pannes_anticipees": detectees / max(len(pannes), 1),
            "avance_mediane_jours": float(np.median(avances)) if avances else None,
            "fausses_alertes": int(sains[pred_col].sum()),
            "machines_saines_avec_alerte": int(sains.loc[sains[pred_col] == 1, GROUP].nunique()),
            "jours_machine_sains": int(len(sains))}


# --------------------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------------------
def main():
    for d in (MODELS_DIR, FIG_DIR, RES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    train, test = prepare_datasets(save=True)
    num, cat = feature_columns(train)
    X_tr, y_tr, g_tr = train[num + cat], train[TARGET], train[GROUP]
    X_te, y_te = test[num + cat], test[TARGET]
    ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())
    print(f"Train : {len(train)} lignes, {y_tr.sum()} positives (ratio négatifs/positifs = {ratio:.0f})")

    cv = StratifiedGroupKFold(n_splits=N_SPLITS_CV, shuffle=True, random_state=RANDOM_STATE)
    resultats, cv_info, probas_test, probas_oof, pipelines = [], {}, {}, {}, {}

    for nom, (pipe, espace, n_iter) in definir_modeles(num, cat, ratio).items():
        t0 = time.time()
        if espace:
            # Recherche aléatoire d'hyperparamètres, validation croisée groupée par machine
            rs = RandomizedSearchCV(pipe, espace, n_iter=n_iter, scoring="average_precision",
                                    cv=cv, random_state=RANDOM_STATE, n_jobs=1, refit=True)
            rs.fit(X_tr, y_tr, groups=g_tr)
            meilleur = rs.best_estimator_
            params = {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                      for k, v in rs.best_params_.items()}
            cv_score = float(rs.best_score_)
            cv_std = float(rs.cv_results_["std_test_score"][rs.best_index_])
        else:
            meilleur = clone(pipe).fit(X_tr, y_tr)
            params, cv_score, cv_std = {}, None, None
        # Prédictions hors pli (out-of-fold) avec les meilleurs paramètres : servent à
        # choisir le seuil sans jamais regarder le test
        oof = cross_val_predict(clone(meilleur), X_tr, y_tr, groups=g_tr, cv=cv,
                                method="predict_proba")[:, 1]
        seuil = choisir_seuil(y_tr, oof) if nom != "Dummy" else 0.5
        p_te = meilleur.predict_proba(X_te)[:, 1]
        probas_test[nom], probas_oof[nom], pipelines[nom] = p_te, oof, meilleur
        cv_info[nom] = {"meilleurs_parametres": params, "cv_pr_auc_moyenne": cv_score,
                        "cv_pr_auc_ecart_type": cv_std,
                        "oof_pr_auc": float(average_precision_score(y_tr, oof)),
                        "seuil_f2_oof": seuil, "duree_s": round(time.time() - t0, 1)}
        m_seuil = metriques(y_te, p_te, seuil)
        m_05 = metriques(y_te, p_te, 0.5)
        test_ev = test.assign(alerte=(p_te >= seuil).astype(int))
        ev = detection_evenements(test_ev, "alerte")
        resultats.append({"modele": nom, **{f"{k}": v for k, v in m_seuil.items()},
                          **{f"{k}_seuil05": v for k, v in m_05.items()
                             if k in ("precision", "rappel", "f1")},
                          **{f"evt_{k}": v for k, v in ev.items()}})
        print(f"{nom:<22} CV PR-AUC={cv_score} | test PR-AUC={m_seuil['pr_auc']:.3f} "
              f"rappel={m_seuil['rappel']:.3f} F1={m_seuil['f1']:.3f} "
              f"({cv_info[nom]['duree_s']} s)")

    res = pd.DataFrame(resultats)
    res.to_csv(RES_DIR / "comparaison_modeles_test.csv", index=False)
    (RES_DIR / "cv_resultats.json").write_text(json.dumps(cv_info, indent=2, ensure_ascii=False),
                                               encoding="utf-8")

    # ---- Sélection du meilleur modèle : sur la PR-AUC de validation croisée (pas le test) ----
    candidats = {k: v for k, v in cv_info.items() if v["cv_pr_auc_moyenne"] is not None}
    best = max(candidats, key=lambda k: candidats[k]["cv_pr_auc_moyenne"])
    seuil_best = cv_info[best]["seuil_f2_oof"]
    print(f"Meilleur modèle (CV PR-AUC) : {best}, seuil = {seuil_best:.4f}")

    # ---- Figures ----
    tracer_matrices(y_te, probas_test, cv_info)
    tracer_courbes(y_te, probas_test)
    analyse_seuil(y_tr, probas_oof[best], best, seuil_best, y_te, probas_test[best])

    # ---- Sauvegarde ----
    artefact = {"pipeline": pipelines[best], "modele": best, "seuil": seuil_best,
                "variables_numeriques": num, "variables_categorielles": cat,
                "horizon_jours": HORIZON}
    joblib.dump(artefact, MODELS_DIR / "best_model.joblib")
    test_out = test[[GROUP, "date", "failure", TARGET, "days_to_failure"]].copy()
    for nom, p in probas_test.items():
        test_out[f"proba_{nom}"] = p
    test_out.to_csv(RES_DIR / "predictions_test.csv", index=False)
    (RES_DIR / "meilleur_modele.json").write_text(json.dumps(
        {"modele": best, "seuil": seuil_best, "critere": "PR-AUC moyenne en validation croisée groupée",
         "regle_seuil": "maximisation du F2 sur prédictions hors pli du train"},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(res.round(3).to_string())


def tracer_matrices(y, probas, cv_info):
    fig, axes = plt.subplots(1, len(probas), figsize=(4 * len(probas), 3.6))
    for ax, (nom, p) in zip(axes, probas.items()):
        s = cv_info[nom]["seuil_f2_oof"]
        cm = confusion_matrix(y, (p >= s).astype(int), labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["Pas de panne", "Panne ≤7j"]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d")
        ax.set_title(f"{nom}\n(seuil = {s:.3f})", fontsize=10)
        ax.set_xlabel("Classe prédite"); ax.set_ylabel("Classe réelle")
    fig.suptitle("Matrices de confusion sur le jeu de test")
    fig.tight_layout(); fig.savefig(FIG_DIR / "matrices_confusion.png", dpi=130); plt.close(fig)


def tracer_courbes(y, probas):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    for nom, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, color=COULEURS[nom], label=f"{nom} (AUC={roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        a2.plot(rc, pr, color=COULEURS[nom], label=f"{nom} (AP={average_precision_score(y, p):.3f})")
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a1.set(xlabel="Taux de faux positifs", ylabel="Rappel (taux de vrais positifs)", title="Courbes ROC")
    a2.axhline(y.mean(), color="k", ls="--", lw=0.8, label=f"Hasard (AP={y.mean():.4f})")
    a2.set(xlabel="Rappel", ylabel="Précision", title="Courbes précision-rappel")
    a1.legend(fontsize=8); a2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "courbes_roc_pr.png", dpi=130); plt.close(fig)


def analyse_seuil(y_tr, oof, nom, seuil, y_te, p_te):
    """Précision / rappel / F2 selon le seuil (hors pli, train) + coût relatif selon hypothèses."""
    prec, rec, s = precision_recall_curve(y_tr, oof)
    f2 = (1 + BETA**2) * prec * rec / np.clip(BETA**2 * prec + rec, 1e-12, None)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(s, prec[:-1], label="Précision"); a1.plot(s, rec[:-1], label="Rappel")
    a1.plot(s, f2[:-1], label="F2", color="k")
    a1.axvline(seuil, color="red", ls="--", label=f"Seuil retenu = {seuil:.3f}")
    a1.set(xlabel="Seuil de probabilité", title=f"{nom} — choix du seuil (hors pli, train)")
    a1.legend(fontsize=8)
    grille = np.unique(np.quantile(oof, np.linspace(0.5, 1, 400)))
    couts = {}
    for r in COUT_RATIOS:
        c = [(r * ((oof < t) & (y_tr == 1)).sum() + ((oof >= t) & (y_tr == 0)).sum()) for t in grille]
        # coût normalisé par celui de la stratégie « aucune alerte » (toutes les pannes manquées)
        c = np.array(c) / (r * y_tr.sum())
        a2.plot(grille, c, label=f"panne manquée = {r} × fausse alerte")
        couts[r] = {"seuil_cout_min": float(grille[int(np.argmin(c))]), "cout_relatif_min": float(c.min())}
    a2.axvline(seuil, color="red", ls="--")
    a2.set(xlabel="Seuil de probabilité", ylabel="Coût relatif (1 = aucune maintenance prédictive)",
           title="Coût selon le seuil (hypothèses)")
    a2.set_xscale("log"); a2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "choix_seuil.png", dpi=130); plt.close(fig)
    # Coût sur le test au seuil retenu (même normalisation)
    pred = p_te >= seuil
    cout_test = {r: float((r * ((~pred) & (y_te == 1)).sum() + (pred & (y_te == 0)).sum())
                          / (r * y_te.sum())) for r in COUT_RATIOS}
    (RES_DIR / "analyse_cout.json").write_text(json.dumps(
        {"oof_train": couts, "test_cout_relatif_au_seuil_retenu": cout_test}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
