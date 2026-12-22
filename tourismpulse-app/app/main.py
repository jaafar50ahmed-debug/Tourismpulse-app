import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.model import load_model, predict, predict_proba_batch
from app.schemas import (BatchRequest, BatchResponse, BookingFeatures,
                         PredictionResponse)

state: dict = {}

# Performances mesurées sur le jeu de test (17 441 réservations), seuil 0,5
MODEL_INFO = {
    "modele": "Gradient Boosting (HistGradientBoosting) optimisé par RandomizedSearchCV",
    "jeu_de_test": 17441,
    "accuracy": 0.8343, "precision": 0.7342, "rappel": 0.6231, "f1": 0.6741, "auc_roc": 0.8964,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model()          # chargé UNE fois au démarrage
    yield
    state.clear()


app = FastAPI(title="TourismPulse — Prédiction d'annulation", version="1.1.0", lifespan=lifespan)

# Origines autorisées pour un client web hébergé ailleurs (variable d'environnement, séparées par des virgules)
origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def root():
    return {"message": "API TourismPulse opérationnelle"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    return MODEL_INFO


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(features: BookingFeatures):
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    try:
        return predict(model, features.model_dump())
    except Exception:
        raise HTTPException(status_code=500, detail="Erreur interne de prédiction")


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch_endpoint(body: BatchRequest):
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    try:
        probas = predict_proba_batch(model, [r.model_dump() for r in body.reservations])
        return {"n": len(probas), "probabilites_annulation": probas}
    except Exception:
        raise HTTPException(status_code=500, detail="Erreur interne de prédiction")
