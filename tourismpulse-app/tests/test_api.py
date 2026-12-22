import pytest
from fastapi.testclient import TestClient
from app.main import app

RISQUE = {"type_hotel": "City Hotel", "delai_reservation_jours": 300, "mois_arrivee": "August",
          "nuits_weekend": 1, "nuits_semaine": 2, "nombre_adultes": 2, "nombre_enfants": 0, "nombre_bebes": 0,
          "formule_repas": "BB", "pays_origine": "PRT", "segment_marche": "Groups", "canal_distribution": "TA/TO",
          "client_recurrent": 0, "annulations_precedentes": 2, "reservations_precedentes_non_annulees": 0,
          "type_chambre_reservee": "A", "modifications_reservation": 0, "type_depot": "Non Refund",
          "jours_liste_attente": 0, "type_client": "Transient", "tarif_journalier_moyen": 90.0,
          "places_parking_requises": 0, "nombre_demandes_speciales": 0}
SUR = {**RISQUE, "type_hotel": "Resort Hotel", "delai_reservation_jours": 5, "segment_marche": "Direct",
       "canal_distribution": "Direct", "annulations_precedentes": 0, "reservations_precedentes_non_annulees": 3,
       "client_recurrent": 1, "type_depot": "No Deposit", "modifications_reservation": 1,
       "places_parking_requises": 1, "nombre_demandes_speciales": 2}

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_root(client):          assert client.get("/").status_code == 200
def test_health(client):        assert client.get("/health").json()["model_loaded"] is True
def test_predict_valid(client):
    r = client.post("/predict", json=RISQUE); assert r.status_code == 200
    assert r.json()["class_name"] in ("annulee", "maintenue")
def test_predict_sur_vs_risque(client):
    p_risque = client.post("/predict", json=RISQUE).json()["probabilities"]["annulee"]
    p_sur = client.post("/predict", json=SUR).json()["probabilities"]["annulee"]
    assert p_risque > p_sur
def test_missing_field(client):
    assert client.post("/predict", json={k: v for k, v in RISQUE.items() if k != "tarif_journalier_moyen"}).status_code == 422
def test_out_of_range(client):
    assert client.post("/predict", json={**RISQUE, "delai_reservation_jours": 9999}).status_code == 422
def test_unknown_category(client):
    assert client.post("/predict", json={**RISQUE, "type_depot": "Bitcoin"}).status_code == 422
def test_probabilities_sum_to_one(client):
    p = client.post("/predict", json=RISQUE).json()["probabilities"]
    assert abs(sum(p.values()) - 1) < 1e-6


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200 and 0 < r.json()["auc_roc"] < 1


def test_batch_valid(client):
    r = client.post("/predict-batch", json={"reservations": [RISQUE, SUR, RISQUE]})
    assert r.status_code == 200
    body = r.json()
    assert body["n"] == 3 and len(body["probabilites_annulation"]) == 3
    assert body["probabilites_annulation"][0] > body["probabilites_annulation"][1]


def test_batch_matches_single(client):
    single = client.post("/predict", json=RISQUE).json()["probabilities"]["annulee"]
    batch = client.post("/predict-batch", json={"reservations": [RISQUE]}).json()["probabilites_annulation"][0]
    assert abs(single - batch) < 1e-9


def test_batch_empty_rejected(client):
    assert client.post("/predict-batch", json={"reservations": []}).status_code == 422


def test_batch_invalid_row_rejected(client):
    assert client.post("/predict-batch", json={"reservations": [RISQUE, {**SUR, "type_depot": "Bitcoin"}]}).status_code == 422


def test_zero_adulte_avec_enfant_accepte(client):
    assert client.post("/predict", json={**RISQUE, "nombre_adultes": 0, "nombre_enfants": 2}).status_code == 200


def test_aucun_client_refuse(client):
    r = client.post("/predict", json={**RISQUE, "nombre_adultes": 0, "nombre_enfants": 0, "nombre_bebes": 0})
    assert r.status_code == 422
