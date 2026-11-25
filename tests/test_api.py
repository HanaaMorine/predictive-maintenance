"""Tests de l'API FastAPI (nécessitent le modèle entraîné : ``python -m src.train``)."""
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.explain import MODEL_PATH

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="modèle non entraîné")


@pytest.fixture(scope="module")
def client():
    # Le bloc `with` déclenche le lifespan (chargement du modèle)
    with TestClient(app) as c:
        yield c


def _obs(jour: int, **kw):
    base = {"date": f"2015-05-{jour:02d}", "metric1": 1e8, "metric2": 0, "metric3": 0, "metric4": 0,
            "metric5": 10, "metric6": 250000, "metric7": 0, "metric9": 0}
    base.update(kw)
    return base


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["modele_charge"] is True
    assert 0 < body["seuil"] < 1


def test_predict_valide(client):
    r = client.post("/predict", json={"device": "S1F0TEST", "observations": [_obs(d) for d in range(1, 8)]})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probabilite_panne"] <= 1.0
    assert body["alerte"] == (body["probabilite_panne"] >= body["seuil"])
    assert body["date"] == "2015-05-07"            # la prédiction porte sur la dernière date
    assert body["horizon_jours"] == 7
    assert 1 <= len(body["explication"]) <= 8


def test_predict_ordre_des_dates_indifferent(client):
    obs = [_obs(d, metric4=d) for d in range(1, 8)]
    r1 = client.post("/predict", json={"device": "S1F0TEST", "observations": obs})
    r2 = client.post("/predict", json={"device": "S1F0TEST", "observations": obs[::-1]})
    assert r1.json()["probabilite_panne"] == pytest.approx(r2.json()["probabilite_panne"])


def test_signaux_de_panne_augmentent_le_risque(client):
    """Cohérence métier : des compteurs metric4/metric7 élevés doivent augmenter le risque."""
    sain = [_obs(d) for d in range(1, 8)]
    degrade = [_obs(d, metric2=200 * d, metric4=20 * d, metric7=8 * d) for d in range(1, 8)]
    p_sain = client.post("/predict", json={"device": "S1F0TEST", "observations": sain}).json()
    p_deg = client.post("/predict", json={"device": "S1F0TEST", "observations": degrade}).json()
    assert p_deg["probabilite_panne"] > p_sain["probabilite_panne"]


def test_une_seule_observation(client):
    r = client.post("/predict", json={"device": "W1F0ABCD", "observations": [_obs(1)]})
    assert r.status_code == 200


@pytest.mark.parametrize("payload", [
    {"device": "S1F0TEST", "observations": []},                                    # liste vide
    {"device": "S1F0TEST", "observations": [_obs(1, metric2=-5)]},                 # valeur négative
    {"device": "S1F0TEST", "observations": [{"date": "2015-05-01", "metric1": 1}]},  # champs manquants
    {"device": "S1F0TEST", "observations": [_obs(1, metric4="abc")]},              # mauvais type
    {"device": "S1F0TEST", "observations": [_obs(1), _obs(1)]},                    # dates dupliquées
    {"device": "S1F0TEST", "observations": [_obs(1, capteur_inconnu=3)]},          # champ inconnu
    {"device": "ab", "observations": [_obs(1)]},                                   # identifiant trop court
    {"observations": [_obs(1)]},                                                   # device manquant
])
def test_predict_invalide(client, payload):
    assert client.post("/predict", json=payload).status_code == 422
