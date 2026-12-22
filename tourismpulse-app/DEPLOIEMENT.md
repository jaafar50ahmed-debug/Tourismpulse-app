# Guide de déploiement — TourismPulse

Quatre options, de la plus simple à la plus complète. **Pour le rendu du mini-projet, les options 1 et 2 suffisent.**

| Option | Quand l'utiliser | Difficulté |
|---|---|---|
| 1. En local | Démonstration devant l'enseignant | ★ |
| 2. Streamlit Community Cloud | Obtenir un lien public gratuit pour l'interface | ★★ |
| 3. Hugging Face Spaces (Docker) | Lien public gratuit, même image que Docker | ★★ |
| 4. Docker Compose / Render | Architecture complète API + interface | ★★★ |

---

## 0. Avant tout : le modèle et les versions

Le modèle (`models/tourismpulse_model.joblib`) est un pipeline scikit-learn. Il doit être rechargé avec **la même version** de scikit-learn.

- Fichier fourni : créé avec **scikit-learn 1.9.1** (déjà figé dans `requirements.txt`).
- Si vous utilisez le `.joblib` produit par **votre** exécution du notebook sur Colab, notez la version (`import sklearn; print(sklearn.__version__)`), mettez-la dans `requirements.txt`, puis relancez `python -m pytest -q`.
- Vérifiez toujours que les noms de colonnes du notebook sont ceux du fichier `app/model.py` (`FEATURES`).

## 1. En local

```bash
python -m venv .venv && .venv\Scripts\activate        # macOS/Linux : source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q                                   # 20 tests doivent réussir
streamlit run client/streamlit_app.py                 # http://localhost:8501
```

## 2. Streamlit Community Cloud (interface seule, gratuit)

1. Créer un dépôt GitHub contenant le dossier `tourismpulse-app` (le `.joblib` fait 1,7 Mo : pas besoin de Git LFS).
2. Aller sur *share.streamlit.io*, se connecter avec GitHub, **Create app**.
3. Choisir le dépôt, la branche, et comme fichier principal : `client/streamlit_app.py`.
4. Dans *Advanced settings*, choisir la version de Python (3.12) ; le fichier `requirements.txt` à la racine est détecté automatiquement.
5. **Deploy**. L'application charge le modèle directement (aucune variable d'environnement à définir).

## 3. Hugging Face Spaces (Docker)

1. Sur *huggingface.co/new-space* : SDK **Docker**, visibilité publique.
2. Dans le dépôt du Space, déposer tout le dossier `tourismpulse-app` **et** un fichier `README.md` commençant par :
   ```yaml
   ---
   title: TourismPulse
   emoji: 🏨
   sdk: docker
   app_port: 7860
   ---
   ```
3. Le `Dockerfile` fourni écoute déjà sur le port 7860 (variable `PORT`). Le Space se construit seul et démarre l'interface.

## 4. Architecture complète : API + interface

### Docker Compose (sur votre machine ou un serveur)

```bash
docker compose up --build
# interface : http://localhost:8501      API (Swagger) : http://localhost:8000/docs
```

L'interface reçoit `TOURISMPULSE_API_URL=http://api:8000` et appelle l'API (`/predict-batch`).

### API seule sur Render (ou Railway)

- *New → Web Service*, dépôt GitHub, runtime **Python 3**.
- Build command : `pip install -r requirements.txt`
- Start command : `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- Test : ouvrir `https://<votre-service>.onrender.com/health` → `{"status":"ok","model_loaded":true}`.
- Puis pour l'interface (Streamlit Cloud ou Space) : définir la variable d'environnement / secret
  `TOURISMPULSE_API_URL=https://<votre-service>.onrender.com`.
- Si un client JavaScript hébergé ailleurs appelle l'API, définir `CORS_ORIGINS=https://votre-site.com` sur l'API.

> Sur l'offre gratuite de Render, le service s'endort après un moment d'inactivité : le premier appel peut prendre une minute.

---

## Liste de contrôle avant la mise en ligne

- [ ] `python -m pytest -q` : 20 tests réussis.
- [ ] La version de scikit-learn de `requirements.txt` correspond au `.joblib`.
- [ ] L'onglet « Plusieurs réservations » fonctionne avec le fichier d'exemple.
- [ ] L'API répond sur `/health` (si utilisée).
- [ ] Aucune donnée personnelle réelle dans le dépôt.
- [ ] Le dépôt ne contient pas d'identifiants ni de secrets (utiliser les variables d'environnement de la plateforme).

## Sécurité (à mentionner dans le rapport)

- L'API valide toutes les entrées (Pydantic : types, bornes, modalités) et renvoie 422 en cas de donnée invalide, 503 / 500 sans trace Python.
- Le lot est limité à 5 000 lignes par appel (20 000 dans l'interface).
- Pour un usage réel : ajouter une authentification (clé d'API), du HTTPS et une limitation de débit.

## Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `ModuleNotFoundError: app` | Lancement depuis un autre dossier | Lancer les commandes depuis `tourismpulse-app/` |
| Avertissement ou erreur au chargement du `.joblib` | Version de scikit-learn différente | Aligner `requirements.txt` (voir section 0) |
| « Colonnes manquantes » à l'import CSV | Noms de colonnes différents | Utiliser les noms de l'encadré « Colonnes attendues » |
| « L'API a refusé les données » | Valeur hors limites ou modalité inconnue | Corriger la ligne indiquée dans le message |
| Interface bloquée sur « Impossible d'obtenir la prédiction » | API éteinte ou mauvaise URL | Vérifier `/health` et `TOURISMPULSE_API_URL` |
