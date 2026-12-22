# TourismPulse — prédiction des annulations de réservations d'hôtel

**TourismPulse est une application web d'aide à la décision qui estime le risque d'annulation d'une réservation hôtelière.** Elle permet d'analyser une réservation ou un fichier CSV, de classer les réservations selon leur niveau de risque et de consulter les performances du modèle.

L'application propose une interface en français avec **Streamlit** et une API **FastAPI**. Elle s'appuie sur un pipeline de machine learning basé sur Gradient Boosting, entraîné sur des données hôtelières. Les scores annoncés pour le modèle sont de 83,4 % d'accuracy, 67,4 % de F1 et 89,6 % d'AUC-ROC.

> TourismPulse fournit une estimation à titre d'aide à la décision : une probabilité prédite ne garantit pas qu'une réservation sera annulée.

## Contenu

```
tourismpulse-app/
├── app/                    API FastAPI
│   ├── main.py             routes : /, /health, /model-info, /predict, /predict-batch
│   ├── model.py            chargement du modèle + prédiction
│   └── schemas.py          validation des données (Pydantic)
├── client/streamlit_app.py interface web en français (3 onglets)
├── models/tourismpulse_model.joblib   pipeline complet (prétraitement + modèle)
├── data/exemple_reservations.csv      400 réservations du jeu de test (jamais vues à l'entraînement)
├── assets/                 figures affichées dans l'onglet « Le modèle »
├── tests/                  20 tests (API + interface)
├── requirements.txt · Dockerfile · docker-compose.yml
└── DEPLOIEMENT.md          guide de déploiement pas à pas
```

## Démarrage rapide (Windows, macOS ou Linux)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux : source .venv/bin/activate)
pip install -r requirements-dev.txt

streamlit run client/streamlit_app.py     # interface seule : http://localhost:8501
```

L'interface charge directement le modèle : l'API n'est pas nécessaire pour la démonstration.

### Mode client / serveur (comme au TP 5)

```bash
uvicorn app.main:app --reload                       # terminal 1 -> API : http://127.0.0.1:8000/docs
set TOURISMPULSE_API_URL=http://127.0.0.1:8000      # terminal 2 (Windows) ; macOS/Linux : export ...
streamlit run client/streamlit_app.py
```

Le bas de la barre latérale indique le mode actif (« modèle chargé directement » ou l'adresse de l'API).

## Utiliser l'interface

| Onglet | Rôle |
|---|---|
| **Une réservation** | Saisir les caractéristiques d'une réservation ; la probabilité d'annulation, le niveau de risque, une action suggérée et les facteurs observés s'actualisent en direct. Boutons « Exemple à risque » / « Exemple sûr ». |
| **Plusieurs réservations (CSV)** | Importer un CSV (colonnes : voir l'encadré dans l'onglet), obtenir les réservations classées par risque, un histogramme, et télécharger le résultat. Si la colonne `reservation_annulee` est présente, l'application compare prédiction et réalité. |
| **Le modèle** | Performances, effet du seuil, variables influentes, matrice de confusion, limites. |

Le **seuil de décision** (barre latérale) règle le compromis détection / fausses alertes ; la précision et le rappel mesurés à chaque seuil sont affichés.

## Tests

```bash
python -m pytest -q        # 20 tests : API (validation, lot, erreurs 422) et interface (exemples, seuil, import CSV)
```

## Appeler l'API directement

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @exemple.json
```

`POST /predict` : une réservation → classe et probabilités. `POST /predict-batch` : jusqu'à 5 000 réservations
(`{"reservations": [...]}`) → liste de probabilités d'annulation. La documentation interactive est sur `/docs`.

## Remarques importantes

- **Version de scikit-learn** : le fichier `.joblib` ne se recharge correctement qu'avec la version qui l'a créé (ici 1.9.1,
  figée dans `requirements.txt`). Si vous réentraînez le modèle sur Colab, remplacez le `.joblib` **et** la version dans `requirements.txt`.
- **Outil d'aide à la décision** : données de deux hôtels portugais (2015-2017) ; une probabilité n'est pas une certitude.
- **Données personnelles** : le modèle n'utilise ni nom ni identifiant, mais ne mettez pas en ligne de vraies données clients sans cadre juridique.
