# CLAUDE.md — Contexte du projet

## Objectif
Maintenance prédictive : **classification de pannes** de machines à partir de données capteurs.
Jeu de données d'origine : `data/raw/predictive_maintenance_dataset.csv`.

## Règles impératives

### Données
- **Ne jamais modifier `data/raw/`** : ces fichiers sont la source de vérité. Toute transformation
  produit un nouveau fichier dans `data/processed/`.
- **Découper train/test AVANT toute normalisation** (et avant tout encodage, imputation,
  sélection de variables ou rééchantillonnage). Les transformations sont ajustées (`fit`) sur le
  train uniquement, puis appliquées au test — sinon fuite de données (data leakage).
  Privilégier les `Pipeline` scikit-learn pour garantir cela, y compris en validation croisée.
- Utiliser un découpage **stratifié** (`stratify=y`) pour conserver la proportion de pannes.

### Évaluation (classes déséquilibrées)
- Métriques de référence : **F1-score, rappel (recall), PR-AUC** (average precision).
- Ne pas se fier à l'accuracy ni à la ROC-AUC seule.
- Le rappel est prioritaire : une panne non détectée coûte plus cher qu'une fausse alerte.
- Toujours afficher la matrice de confusion et comparer à une baseline.
- Rééquilibrage éventuel (class_weight, scale_pos_weight, SMOTE…) uniquement sur le train.

### Code
- **Code commenté en français.**
- Code réutilisable dans `src/`, exploration dans `notebooks/`.
- Modèles sauvegardés avec `joblib` dans `models/` (les `.pkl` ne sont pas versionnés).
- Figures dans `reports/figures/`, résultats dans `reports/results/`, exports Power BI dans `reports/powerbi/`.
- Fixer `random_state` pour la reproductibilité.

### Communication
- **Toujours expliquer les choix** (méthode, paramètres, métriques, alternatives écartées) et leur justification.

## Stack
pandas, numpy, scikit-learn, xgboost, shap, matplotlib, seaborn, jupyter,
FastAPI + uvicorn (`api/`), Streamlit (`app/`), pytest, joblib, requests.

Environnement virtuel : `.venv/` (Windows : `.venv\Scripts\Activate.ps1`).

## Description des données (`data/raw/predictive_maintenance_dataset.csv`)
- **124 494 lignes × 12 colonnes**, aucune valeur manquante, 1 ligne dupliquée (à supprimer).
- Format **panel / série temporelle** : 1 ligne = 1 machine (`device`) × 1 jour (`date`).
  - `date` : chaîne `M/J/AAAA`, du **2015-01-01 au 2015-11-02** (304 jours distincts).
  - `device` : identifiant de machine (1 169 machines, de 1 à 304 lignes chacune, médiane 84).
    Les 4 premiers caractères (`S1F0`, `W1F1`, `Z1F0`…) semblent coder une famille / un modèle.
  - `failure` : **variable cible** binaire (0/1) — **106 pannes seulement (0,085 %)**,
    106 machines distinctes en panne (au plus 1 panne par machine). 95 % des pannes surviennent
    le dernier jour d'observation de la machine (machine retirée ensuite).
  - `metric1` … `metric9` : 9 mesures capteurs anonymisées, entières (int64), très asymétriques.
    `metric8` est **strictement identique** à `metric7` (doublon à supprimer).
    `metric1` (~124 k valeurs distinctes) et `metric6` sont quasi continues ; les autres sont des
    compteurs majoritairement nuls (`metric2`, `metric4`, `metric7` non nuls bien plus souvent
    les jours de panne).
- Conséquences : plusieurs lignes par machine et données temporelles → **découpage par machine
  (groupes)**, jamais aléatoire ligne à ligne ; variables de tendance calculées par machine en
  n'utilisant que le passé.
