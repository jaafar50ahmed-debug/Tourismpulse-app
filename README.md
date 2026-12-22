<div align="center">

# TourismPulse
### Prédiction du risque d’annulation des réservations hôtelières

**Une application web d’aide à la décision, propulsée par le Machine Learning.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

[Découvrir le code source](https://github.com/jaafar50ahmed-debug/Tourismpulse-app/tree/main/tourismpulse-app) · [Voir les captures](#-aperçu-de-lapplication) · [Performances](#-performances-du-modèle)

</div>

---

## Présentation

**TourismPulse** estime la probabilité d’annulation d’une réservation hôtelière à partir de ses caractéristiques. L’application associe une **interface en français développée avec Streamlit**, une **API FastAPI** et un pipeline de **Machine Learning fondé sur Gradient Boosting**.

L’objectif est de permettre une analyse rapide des réservations et de soutenir les décisions opérationnelles des professionnels de l’hôtellerie.

> **Important :** les probabilités produites sont des estimations statistiques et non des certitudes d’annulation.

##  Fonctionnalités

- **Prédiction individuelle :** analyser une réservation et estimer son risque d’annulation.
- **Analyse par lot :** importer un fichier CSV contenant plusieurs réservations.
- **Classification des risques :** distinguer les réservations selon leur niveau de risque.
- **Consultation des performances :** retrouver les indicateurs d’évaluation du modèle.
- **Interface en français :** accéder aux résultats dans une application Streamlit.

## Aperçu de l’application

<div align="center">

<img src="https://github.com/user-attachments/assets/a2d209ff-b9b1-4286-9007-603ed9dee355" alt="TourismPulse — capture d’écran 1" width="750" />

<br />

<img src="https://github.com/user-attachments/assets/124a8e80-3dd0-496b-b4b1-c37768c7509c" alt="TourismPulse — capture d’écran 2" width="750" />

<br />

<img src="https://github.com/user-attachments/assets/61d84c1c-943d-491a-8ad3-6a31b35087f4" alt="TourismPulse — capture d’écran 3" width="750" />

<br />

<img src="https://github.com/user-attachments/assets/016648ea-28cc-4e1d-934f-46e49a7cd1f5" alt="TourismPulse — capture d’écran 4" width="750" />

</div>

## Performances du modèle

Le modèle **Gradient Boosting optimisé**, présenté dans le notebook `TourismPulse_FR.ipynb`, affiche les résultats suivants :

| Indicateur | Score annoncé |
|:--|--:|
| **Accuracy** (exactitude globale) | **83,4 %** |
| **F1-score** (équilibre précision/rappel) | **67,4 %** |
| **AUC-ROC** (capacité de discrimination) | **89,6 %** |

Ces valeurs sont celles annoncées pour le projet ; leur reproduction dépend des données, du découpage et de la procédure d’évaluation utilisés dans le notebook.

## Architecture générale

1. **Streamlit** recueille les informations de réservation ou un fichier CSV.
2. **FastAPI** reçoit les demandes de prédiction.
3. Le **pipeline de Machine Learning** prépare les données et applique le modèle entraîné.
4. L’interface affiche les probabilités et les niveaux de risque estimés.

| Composant | Rôle |
|:--|:--|
| Python | Développement et traitement des données |
| Streamlit | Interface web interactive |
| FastAPI | Service API de prédiction |
| Scikit-learn / Gradient Boosting | Classification des réservations |
| Jupyter Notebook | Expérimentation et entraînement |
| CSV | Analyse de plusieurs réservations |

##  Installation et exécution

### 1. Cloner le projet

```bash
git clone https://github.com/jaafar50ahmed-debug/Tourismpulse-app.git
cd Tourismpulse-app/tourismpulse-app
```

### 2. Créer un environnement virtuel

```bash
python -m venv .venv
```

Sous **Windows / PowerShell** :

```powershell
.\.venv\Scripts\Activate.ps1
```

Sous **Linux / macOS** :

```bash
source .venv/bin/activate
```

### 3. Installer les dépendances

Si un fichier `requirements.txt` est présent dans le dossier de l’application :

```bash
pip install -r requirements.txt
```

### 4. Lancer les services

L’application utilise **deux composants**, l’API FastAPI et l’interface Streamlit. Lancez d’abord l’API, puis l’interface dans un second terminal.

> **À vérifier dans le dépôt :** les noms exacts des modules Python, les points d’entrée et les éventuelles variables d’environnement n’ont pas pu être confirmés. Les commandes de lancement doivent être adaptées aux fichiers réels du projet.

##  Cas d’utilisation

- **Réception et réservation :** identifier les dossiers nécessitant une attention particulière.
- **Analyse opérationnelle :** examiner le risque sur un ensemble de réservations.
- **Aide à la décision :** compléter l’analyse humaine par un indicateur prédictif.

##  Limites et bonnes pratiques

- Le score représente un **risque estimé**, pas une annulation certaine.
- Les performances observées peuvent varier sur de nouvelles données.
- Les résultats ne doivent pas servir seuls à prendre des décisions affectant les clients.
- Il convient de vérifier la qualité des données saisies et des fichiers importés.

##  Auteur

**Jaafar Ahmed**  
GitHub : [@jaafar50ahmed-debug](https://github.com/jaafar50ahmed-debug)  
Projet : [TourismPulse](https://github.com/jaafar50ahmed-debug/Tourismpulse-app/tree/main/tourismpulse-app)

---

<div align="center">

**TourismPulse · Transformer les données de réservation en informations utiles à la décision.**

</div>
