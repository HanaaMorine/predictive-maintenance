"""API de prédiction de pannes (FastAPI).

Endpoints :
- ``GET  /health``  : état du service et du modèle chargé ;
- ``POST /predict`` : probabilité de panne dans les 7 prochains jours pour une machine,
  à partir de ses observations récentes, avec l'explication SHAP de la prédiction.

Pourquoi envoyer plusieurs jours ? Le modèle utilise des variables d'historique
(moyennes/maxima sur 7 jours, variations, maxima cumulés). On envoie donc les dernières
observations de la machine (idéalement au moins 7 jours) ; la prédiction porte sur la
**dernière** observation. Avec un seul jour, l'API fonctionne mais les variables
d'historique sont moins informatives.

Lancement : ``uvicorn api.main:app --reload``
"""
from __future__ import annotations

import datetime as dt
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.explain import MODEL_PATH, _explainer, charger_artefact, explication_locale
from src.preprocessing import build_features

ETAT: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle une seule fois au démarrage (et non à chaque requête)."""
    if MODEL_PATH.exists():
        art = charger_artefact()
        ETAT["artefact"] = art
        # Explainer créé une fois ; un modèle linéaire nécessiterait un jeu de fond
        if hasattr(art["pipeline"].named_steps["clf"], "feature_importances_"):
            ETAT["explainer"] = _explainer(art)
    yield
    ETAT.clear()


app = FastAPI(title="API Maintenance prédictive", version="1.0.0", lifespan=lifespan,
              description="Prédit le risque de panne d'une machine dans les 7 prochains jours.")


# --------------------------------------------------------------------------------------
# Schémas Pydantic (validation des entrées / sorties)
# --------------------------------------------------------------------------------------
class Observation(BaseModel):
    """Mesures capteurs d'une machine pour une journée."""
    model_config = ConfigDict(extra="forbid")  # rejette les champs inconnus (fautes de frappe)

    date: dt.date
    metric1: float = Field(ge=0)
    metric2: float = Field(ge=0)
    metric3: float = Field(ge=0)
    metric4: float = Field(ge=0)
    metric5: float = Field(ge=0)
    metric6: float = Field(ge=0)
    metric7: float = Field(ge=0)
    metric8: float | None = Field(default=None, ge=0, description="Ignorée (copie de metric7)")
    metric9: float = Field(ge=0)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "device": "S1F0GPFZ",
        "observations": [
            {"date": "2015-05-01", "metric1": 123456789, "metric2": 0, "metric3": 0, "metric4": 0,
             "metric5": 12, "metric6": 250000, "metric7": 0, "metric9": 0},
            {"date": "2015-05-02", "metric1": 98765432, "metric2": 64, "metric3": 0, "metric4": 3,
             "metric5": 12, "metric6": 250500, "metric7": 8, "metric9": 0},
        ]}})

    device: str = Field(min_length=4, max_length=32, description="Identifiant machine (ex. S1F0GPFZ)")
    observations: list[Observation] = Field(min_length=1, max_length=400)

    @field_validator("observations")
    @classmethod
    def dates_uniques(cls, obs: list[Observation]) -> list[Observation]:
        dates = [o.date for o in obs]
        if len(set(dates)) != len(dates):
            raise ValueError("Chaque date ne doit apparaître qu'une seule fois.")
        return obs


class Contribution(BaseModel):
    variable: str
    valeur: float
    contribution: float


class PredictResponse(BaseModel):
    device: str
    date: dt.date
    probabilite_panne: float
    seuil: float
    alerte: bool
    horizon_jours: int
    modele: str
    explication: list[Contribution]


# --------------------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------------------
@app.get("/health")
def health():
    art = ETAT.get("artefact")
    return {"status": "ok", "modele_charge": art is not None,
            "modele": art["modele"] if art else None,
            "seuil": art["seuil"] if art else None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    art = ETAT.get("artefact")
    if art is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible : lancer `python -m src.train`.")
    # Construction du même tableau que les données brutes, puis des mêmes variables
    df = pd.DataFrame([o.model_dump(exclude={"metric8"}) for o in req.observations])
    df["date"] = pd.to_datetime(df["date"])
    df["device"] = req.device
    feats = build_features(df)
    derniere = feats.iloc[[-1]]  # build_features trie par date : dernière observation
    X = derniere[art["variables_numeriques"] + art["variables_categorielles"]]
    proba = float(art["pipeline"].predict_proba(X)[0, 1])
    expl = explication_locale(art, X, top=8, explainer=ETAT.get("explainer"))
    return PredictResponse(device=req.device, date=derniere["date"].iloc[0].date(),
                           probabilite_panne=proba, seuil=art["seuil"], alerte=proba >= art["seuil"],
                           horizon_jours=art["horizon_jours"], modele=art["modele"],
                           explication=expl)
