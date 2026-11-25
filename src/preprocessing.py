"""Préparation des données de maintenance prédictive.

Étapes :
1. chargement et nettoyage des données brutes (sans jamais modifier ``data/raw/``) ;
2. création de la cible « panne dans les ``HORIZON`` prochains jours » ;
3. création de variables d'historique par machine (n'utilisant que le passé) ;
4. découpage train/test **par machine** (groupes), stratifié sur la cible ;
5. construction des préprocesseurs scikit-learn (ajustés uniquement sur le train,
   à l'intérieur des ``Pipeline``).

Lancement : ``python -m src.preprocessing`` (écrit les jeux dans ``data/processed/``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------------------
# Constantes
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "predictive_maintenance_dataset.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "reports" / "results"

RANDOM_STATE = 42
HORIZON = 7          # la cible vaut 1 si une panne survient dans les 7 jours (jour J inclus)
WINDOW = "7D"        # fenêtre glissante (en jours calendaires) des variables d'historique
TEST_SIZE = 0.2      # ~20 % des machines dans le jeu de test (1 pli sur 5)

# metric8 est un doublon exact de metric7 : elle est supprimée
METRICS = ["metric1", "metric2", "metric3", "metric4", "metric5", "metric6", "metric7", "metric9"]
# Compteurs « d'événements » (majoritairement nuls) : on suit leurs maxima/moyennes récents
COUNTERS = ["metric2", "metric3", "metric4", "metric7", "metric9"]
TARGET = "target"
GROUP = "device"
CAT_FEATURES = ["famille"]


# --------------------------------------------------------------------------------------
# 1. Chargement / nettoyage
# --------------------------------------------------------------------------------------
def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    """Charge le CSV brut et applique un nettoyage minimal (aucune statistique apprise).

    - conversion de ``date`` en datetime ;
    - suppression de la ligne dupliquée ;
    - suppression de ``metric8`` (copie exacte de ``metric7``) ;
    - tri par machine puis date (indispensable pour les variables d'historique).
    """
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df = df.drop_duplicates()
    if "metric8" in df.columns:
        df = df.drop(columns="metric8")
    return df.sort_values([GROUP, "date"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 2. Cible à horizon
# --------------------------------------------------------------------------------------
def add_target(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Ajoute ``days_to_failure`` et la cible binaire ``target``.

    ``target = 1`` si la machine tombe en panne entre le jour J et J + horizon - 1.
    Prédire la panne quelques jours à l'avance laisse le temps de planifier une
    intervention, contrairement à une détection le jour même.
    ``days_to_failure`` sert uniquement à l'évaluation : il ne doit JAMAIS être utilisé
    comme variable explicative (il contient l'avenir).
    """
    df = df.copy()
    pannes = df.loc[df["failure"] == 1, [GROUP, "date"]].rename(columns={"date": "date_panne"})
    # Pour chaque ligne : prochaine date de panne de la même machine (>= date courante)
    df = df.sort_values("date")
    pannes = pannes.sort_values("date_panne")
    df = pd.merge_asof(df, pannes, left_on="date", right_on="date_panne",
                       by=GROUP, direction="forward")
    df["days_to_failure"] = (df["date_panne"] - df["date"]).dt.days
    df[TARGET] = (df["days_to_failure"] < horizon).astype(int)  # NaN -> False -> 0
    return df.drop(columns="date_panne").sort_values([GROUP, "date"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 3. Variables d'historique
# --------------------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crée les variables explicatives à partir des mesures du jour et du passé récent.

    Toutes les variables sont calculées **par machine** et uniquement avec les jours
    précédents (fenêtres glissantes « vers l'arrière ») : aucune information future ni
    aucune statistique d'une autre machine n'est utilisée, donc ce calcul peut être fait
    avant le découpage sans créer de fuite. La même fonction est utilisée par l'API.
    """
    df = df.sort_values([GROUP, "date"]).reset_index(drop=True)
    out = df.copy()
    g = df.groupby(GROUP, sort=False)

    # Famille de machine : 4 premiers caractères de l'identifiant (S1F0, W1F1, Z1F0…)
    out["famille"] = df[GROUP].str[:4]

    # Variation par rapport à l'observation précédente (0 pour la première)
    for m in METRICS:
        out[f"{m}_diff"] = g[m].diff().fillna(0)

    # Fenêtres glissantes temporelles (7 jours calendaires, jour courant inclus)
    roll = (df.set_index("date").groupby(GROUP, sort=False)[METRICS]
              .rolling(WINDOW, min_periods=1))
    moy = roll.mean().reset_index(drop=True)
    mx = roll.max().reset_index(drop=True)
    for m in METRICS:
        out[f"{m}_mean7"] = moy[m].values
    for m in COUNTERS:
        out[f"{m}_max7"] = mx[m].values
    # Écart de metric6 (variable continue) à sa moyenne récente : détecte une dérive
    out["metric6_ecart7"] = out["metric6"] - out["metric6_mean7"]

    # Historique cumulé : valeur maximale atteinte depuis le début du suivi
    for m in ["metric2", "metric4", "metric7"]:
        out[f"{m}_cummax"] = g[m].cummax()
    return out


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Retourne (variables numériques, variables catégorielles) utilisées par les modèles."""
    exclues = {GROUP, "date", "failure", TARGET, "days_to_failure", *CAT_FEATURES}
    num = [c for c in df.columns if c not in exclues]
    return num, list(CAT_FEATURES)


# --------------------------------------------------------------------------------------
# 4. Découpage train / test par machine
# --------------------------------------------------------------------------------------
def split_by_device(df: pd.DataFrame, random_state: int = RANDOM_STATE):
    """Découpage train/test par machine, stratifié sur la cible.

    Toutes les lignes d'une même machine vont du même côté : le modèle est évalué sur
    des machines qu'il n'a jamais vues (sinon il pourrait « reconnaître » une machine et
    son historique). ``StratifiedGroupKFold`` à 5 plis garde ~20 % des machines en test
    tout en conservant une proportion de lignes positives proche entre train et test.
    """
    n_splits = int(round(1 / TEST_SIZE))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(df, df[TARGET], groups=df[GROUP]))
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    assert set(train[GROUP]).isdisjoint(set(test[GROUP])), "Fuite : machine présente des deux côtés"
    return train.reset_index(drop=True), test.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 5. Préprocesseurs scikit-learn (ajustés dans les Pipeline, donc sur le train seulement)
# --------------------------------------------------------------------------------------
def _signed_log1p(x):
    """log(1 + |x|) signé : compresse les très grandes valeurs en gardant le signe des variations."""
    return np.sign(x) * np.log1p(np.abs(x))


def make_preprocessor(num_cols: list[str], cat_cols: list[str], scale: bool) -> ColumnTransformer:
    """Préprocesseur commun.

    - ``scale=True`` (régression logistique) : log signé + standardisation, car le modèle
      linéaire est sensible aux échelles et aux valeurs extrêmes ;
    - ``scale=False`` (arbres) : variables numériques laissées telles quelles, les arbres
      étant invariants aux transformations monotones.
    - catégorielles : encodage one-hot ; ``handle_unknown='ignore'`` protège contre une
      famille de machine inconnue en production.
    """
    if scale:
        num_pipe = Pipeline([
            ("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ])
    else:
        num_pipe = "passthrough"
    return ColumnTransformer(
        [("num", num_pipe, num_cols),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
        verbose_feature_names_out=False,
    )


def prepare_datasets(save: bool = True):
    """Chaîne complète : chargement -> cible -> variables -> découpage. Retourne (train, test)."""
    df = build_features(add_target(load_raw()))
    train, test = split_by_device(df)
    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        train.to_csv(PROCESSED_DIR / "train.csv", index=False)
        test.to_csv(PROCESSED_DIR / "test.csv", index=False)
        num, cat = feature_columns(train)
        resume = {
            "horizon_jours": HORIZON,
            "n_variables_numeriques": len(num), "variables_numeriques": num,
            "variables_categorielles": cat,
            "train": {"lignes": len(train), "machines": int(train[GROUP].nunique()),
                      "lignes_positives": int(train[TARGET].sum()),
                      "taux_positif_pct": round(100 * train[TARGET].mean(), 3),
                      "pannes": int(train["failure"].sum())},
            "test": {"lignes": len(test), "machines": int(test[GROUP].nunique()),
                     "lignes_positives": int(test[TARGET].sum()),
                     "taux_positif_pct": round(100 * test[TARGET].mean(), 3),
                     "pannes": int(test["failure"].sum())},
        }
        (RESULTS_DIR / "preparation_resume.json").write_text(
            json.dumps(resume, indent=2, ensure_ascii=False), encoding="utf-8")
    return train, test


if __name__ == "__main__":
    tr, te = prepare_datasets()
    print(json.loads((RESULTS_DIR / "preparation_resume.json").read_text(encoding="utf-8")))
