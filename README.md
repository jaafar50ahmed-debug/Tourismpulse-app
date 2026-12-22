

Application web (interface Streamlit + API FastAPI) construite autour du modèle entraîné dans le notebook
`TourismPulse_FR.ipynb` (Gradient Boosting optimisé : accuracy 83,4 %, F1 67,4 %, AUC-ROC 89,6 %).
**TourismPulse est une application web d'aide à la décision qui estime le risque d'annulation d'une réservation hôtelière.** Elle permet d'analyser une réservation ou un fichier CSV, de classer les réservations selon leur niveau de risque et de consulter les performances du modèle.

L'application propose une interface en français avec **Streamlit** et une API **FastAPI**. Elle s'appuie sur un pipeline de machine learning basé sur Gradient Boosting, entraîné sur des données hôtelières. Les scores annoncés pour le modèle sont de 83,4 % d'accuracy, 67,4 % de F1 et 89,6 % d'AUC-ROC.

> TourismPulse fournit une estimation à titre d'aide à la décision : une probabilité prédite ne garantit pas qu'une réservation sera annulée.
<img width="906" height="289" alt="{FB05C5EC-BBB9-4CED-8103-26A4ADAAB0E5}" src="https://github.com/user-attachments/assets/a2d209ff-b9b1-4286-9007-603ed9dee355" />
