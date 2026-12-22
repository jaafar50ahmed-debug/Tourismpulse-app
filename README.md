

Application web (interface Streamlit + API FastAPI) construite autour du modèle entraîné dans le notebook
`TourismPulse_FR.ipynb` (Gradient Boosting optimisé : accuracy 83,4 %, F1 67,4 %, AUC-ROC 89,6 %).
**TourismPulse est une application web d'aide à la décision qui estime le risque d'annulation d'une réservation hôtelière.** Elle permet d'analyser une réservation ou un fichier CSV, de classer les réservations selon leur niveau de risque et de consulter les performances du modèle.

L'application propose une interface en français avec **Streamlit** et une API **FastAPI**. Elle s'appuie sur un pipeline de machine learning basé sur Gradient Boosting, entraîné sur des données hôtelières. Les scores annoncés pour le modèle sont de 83,4 % d'accuracy, 67,4 % de F1 et 89,6 % d'AUC-ROC.

> TourismPulse fournit une estimation à titre d'aide à la décision : une probabilité prédite ne garantit pas qu'une réservation sera annulée.
<div align="center">

  <img src="https://github.com/user-attachments/assets/a2d209ff-b9b1-4286-9007-603ed9dee355"
       alt="TourismPulse - Interface principale"
       width="750" />

  <br><br>

  <img src="https://github.com/user-attachments/assets/124a8e80-3dd0-496b-b4b1-c37768c7509c"
       alt="TourismPulse - Analyse des réservations"
       width="750" />

  <br><br>

  <img src="https://github.com/user-attachments/assets/61d84c1c-943d-491a-8ad3-6a31b35087f4"
       alt="TourismPulse - Prédiction du risque"
       width="750" />

  <br><br>

  <img src="https://github.com/user-attachments/assets/016648ea-28cc-4e1d-934f-46e49a7cd1f5"
       alt="TourismPulse - Performances du modèle"
       width="750" />

</div>

> 


