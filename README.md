# Maintenance prédictive — anticiper les pannes de machines

Projet de bout en bout : à partir de relevés quotidiens de 9 capteurs sur une flotte de
1 169 machines, prédire **si une machine va tomber en panne dans les 7 prochains jours**,
expliquer chaque prédiction (SHAP) et servir le modèle via une API et une application web.

📄 Rapport détaillé : [`reports/rapport_maintenance_predictive.pdf`](reports/rapport_maintenance_predictive.pdf)

## Objectif
Une panne non détectée coûte bien plus cher qu'une inspection inutile. L'objectif est donc
de **détecter le maximum de pannes à l'avance (rappel)** tout en gardant un volume de
fausses alertes acceptable pour les équipes de maintenance.

## Données
Source : jeu de données Kaggle **« Predictive Maintenance Dataset »** (Himanshu Agarwal, licence MIT) —
<https://www.kaggle.com/datasets/hiimanshuagarwal/predictive-maintenance-dataset>.
Les données ne sont pas versionnées dans ce dépôt : télécharger le fichier
`predictive_maintenance_dataset.csv` et le placer dans `data/raw/`.

`data/raw/predictive_maintenance_dataset.csv` — 124 494 lignes (machine × jour), du
01/01/2015 au 02/11/2015, 1 169 machines, 9 capteurs anonymisés (`metric1`…`metric9`).
**106 pannes seulement (0,085 % des lignes)** : déséquilibre extrême.
`metric8` est un doublon exact de `metric7`.

## Démarche
1. **EDA** (`notebooks/01_eda.ipynb`) : structure panel, déséquilibre, activation des
   compteurs `metric2`, `metric4`, `metric7` dans les jours précédant une panne.
2. **Préparation** (`src/preprocessing.py`)
   - cible reformulée : *panne dans les 7 jours* (jour J inclus) → laisse le temps d'agir ;
   - variables d'historique **par machine et uniquement passées** : variations, moyennes et
     maxima glissants sur 7 jours, maxima cumulés, famille de machine (33 numériques + 1 catégorielle) ;
   - **découpage par machine** (`StratifiedGroupKFold`) : 934 machines en train, 235 en test,
     aucune machine des deux côtés ;
   - transformations (log, standardisation, one-hot) dans des `Pipeline` scikit-learn → ajustées
     sur le train uniquement, y compris en validation croisée.
3. **Modélisation** (`src/train.py`) : Dummy, régression logistique (baseline), Random Forest,
   XGBoost ; pondération des classes ; recherche aléatoire d'hyperparamètres en validation
   croisée groupée (4 plis) optimisant la PR-AUC ; **seuil choisi sur les prédictions hors pli
   du train** (maximisation du F2) ; le test n'est utilisé qu'une fois.
4. **Explicabilité** (`src/explain.py`) : SHAP global, summary plot, 3 cas individuels.
5. **Déploiement** : API FastAPI (`api/`), application Streamlit (`app/`), tests `pytest`.
6. **Restitution** : export Power BI (`reports/powerbi/`) et rapport PDF (`src/report.py`).

## Résultats (jeu de test : 235 machines, 24 pannes, 152 lignes positives)

| Modèle | PR-AUC CV (train) | PR-AUC test | Rappel | Précision | F1 | Pannes anticipées |
|---|---|---|---|---|---|---|
| Dummy (hasard) | – | 0,006 | 0,013 | 0,013 | 0,013 | 2 / 24 |
| Régression logistique | 0,206 ± 0,079 | **0,173** | 0,467 | 0,198 | **0,278** | 14 / 24 |
| Random Forest | 0,163 ± 0,058 | 0,074 | 0,474 | 0,103 | 0,169 | 13 / 24 |
| **XGBoost (retenu)** | **0,243 ± 0,063** | 0,121 | 0,421 | 0,116 | 0,181 | **15 / 24** |

- Le modèle retenu est **XGBoost**, choisi sur la PR-AUC en validation croisée (le test ne sert
  pas à choisir). Seuil de décision : **0,444**.
- Au niveau métier, il **anticipe 15 pannes sur 24 (62,5 %)**, avec une avance médiane de
  **5 jours**, pour 490 jours-machine en fausse alerte (sur 24 590 jours-machine sains,
  concentrés sur 21 machines).
- Sur le test, la régression logistique fait mieux en PR-AUC : avec seulement 24 pannes en
  test, l'écart entre modèles est du même ordre que la variabilité observée entre plis de CV.
  Voir le rapport pour la discussion.
- Variables les plus influentes (SHAP) : `metric4`, `metric6`, `metric7_max7`, `metric2`,
  `metric7_cummax`.

## Installation
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Placer le fichier de données dans `data/raw/predictive_maintenance_dataset.csv`
(téléchargement : voir la section [Données](#données)).

### Fichiers générés non versionnés
Les fichiers qui reprennent ligne à ligne des valeurs du jeu de données ne sont pas publiés ;
ils se régénèrent localement après téléchargement des données :

| Fichier | Commande |
|---|---|
| `data/processed/train.csv`, `test.csv` | `python -m src.preprocessing` |
| `models/best_model.joblib`, `reports/results/predictions_test.csv` | `python -m src.train` (≈ 15 min) |
| `reports/powerbi/powerbi_data.csv` | `python -m src.export_powerbi` (après `src.train` et `src.explain`) |

## Lancement
```powershell
# 1. Préparation + entraînement (≈ 15 min) + explicabilité + exports
python -m src.preprocessing
python -m src.train
python -m src.explain
python -m src.export_powerbi
python -m src.report            # génère reports/rapport_maintenance_predictive.pdf

# 2. API (http://127.0.0.1:8000/docs pour la documentation interactive)
uvicorn api.main:app --reload

# 3. Application Streamlit (dans un second terminal, l'API doit tourner)
streamlit run app/app.py

# 4. Tests
pytest
```

Exemple d'appel :
```powershell
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"device\":\"S1F0TEST\",\"observations\":[{\"date\":\"2015-05-02\",\"metric1\":1e8,\"metric2\":500,\"metric3\":0,\"metric4\":40,\"metric5\":10,\"metric6\":250000,\"metric7\":16,\"metric9\":0}]}'
```

## Structure
```
data/raw/            données d'origine (jamais modifiées, non versionnées)
data/processed/      train.csv / test.csv générés
notebooks/           01_eda.ipynb (exécuté)
src/                 preprocessing.py, train.py, explain.py, export_powerbi.py, report.py
models/              best_model.joblib (non versionné)
api/main.py          API FastAPI
app/app.py           application Streamlit
tests/               tests pytest (préparation + API)
reports/figures/     graphiques
reports/results/     métriques (CSV / JSON)
reports/powerbi/     propositions de visuels (export Power BI généré, non versionné)
```

## Limites
Peu de pannes (106) → métriques instables ; capteurs anonymisés ; probabilités XGBoost non
calibrées ; découpage par machine et non par date. Détails et pistes dans le rapport.
