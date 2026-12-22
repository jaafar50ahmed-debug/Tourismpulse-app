"""Chargement du modèle et prédictions (utilisable sans serveur)."""
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "tourismpulse_model.joblib"

# Colonnes attendues par le pipeline (mêmes noms et même ordre qu'à l'entraînement)
FEATURES = [
    "type_hotel", "delai_reservation_jours", "mois_arrivee", "nuits_weekend", "nuits_semaine",
    "nombre_adultes", "nombre_enfants", "nombre_bebes", "formule_repas", "pays_origine",
    "segment_marche", "canal_distribution", "client_recurrent", "annulations_precedentes",
    "reservations_precedentes_non_annulees", "type_chambre_reservee", "modifications_reservation",
    "type_depot", "jours_liste_attente", "type_client", "tarif_journalier_moyen",
    "places_parking_requises", "nombre_demandes_speciales",
]


def load_model():
    """Charge le pipeline complet (prétraitement + classifieur) sauvegardé avec joblib."""
    return joblib.load(MODEL_PATH)


def predict(model, features: dict) -> dict:
    """Prédit une réservation : classe et probabilités."""
    df = pd.DataFrame([features])[FEATURES]
    proba = model.predict_proba(df)[0]
    class_id = int(proba.argmax())
    return {
        "class_id": class_id,
        "class_name": "annulee" if class_id == 1 else "maintenue",
        "probabilities": {"maintenue": float(proba[0]), "annulee": float(proba[1])},
    }


def predict_proba_batch(model, rows: list[dict]) -> list[float]:
    """Probabilité d'annulation pour plusieurs réservations."""
    df = pd.DataFrame(rows)[FEATURES]
    return [float(p) for p in model.predict_proba(df)[:, 1]]
