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
