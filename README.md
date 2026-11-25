# Maintenance prédictive — détection de pannes

Projet de classification visant à prédire les pannes de machines à partir de données capteurs.

## Structure

```
data/
  raw/          # données d'origine (ne jamais modifier)
  processed/    # données nettoyées / transformées
notebooks/      # exploration et expérimentations
src/            # code source réutilisable (préparation, features, entraînement)
models/         # modèles entraînés (.pkl non versionnés)
api/            # API de prédiction (FastAPI)
app/            # interface utilisateur (Streamlit)
reports/
  figures/      # graphiques
  results/      # métriques et résultats
  powerbi/      # exports pour Power BI
```

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Lancement

```powershell
# API
uvicorn api.main:app --reload

# Application Streamlit
streamlit run app/app.py

# Tests
pytest
```

## Évaluation

Les classes étant déséquilibrées, les modèles sont évalués avec le **F1-score**, le **rappel** et la **PR-AUC** plutôt que l'accuracy.
