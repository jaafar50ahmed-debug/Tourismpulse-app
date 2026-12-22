from typing import Literal
from pydantic import BaseModel, Field, model_validator

class BookingFeatures(BaseModel):
    # Données d'une réservation envoyées par le client
    type_hotel: Literal['City Hotel', 'Resort Hotel']
    delai_reservation_jours: int = Field(..., ge=0, le=600, examples=[60])
    mois_arrivee: Literal['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
    nuits_weekend: int = Field(..., ge=0, le=20, examples=[1])
    nuits_semaine: int = Field(..., ge=0, le=50, examples=[2])
    nombre_adultes: int = Field(..., ge=0, le=10, examples=[2])
    nombre_enfants: int = Field(..., ge=0, le=10, examples=[0])
    nombre_bebes: int = Field(..., ge=0, le=10, examples=[0])
    formule_repas: Literal['BB', 'FB', 'HB', 'SC', 'Undefined']
    pays_origine: str = Field(..., min_length=2, max_length=7, examples=["PRT"])
    segment_marche: Literal['Aviation', 'Complementary', 'Corporate', 'Direct', 'Groups', 'Offline TA/TO', 'Online TA', 'Undefined']
    canal_distribution: Literal['Corporate', 'Direct', 'GDS', 'TA/TO', 'Undefined']
    client_recurrent: int = Field(..., ge=0, le=1, examples=[0])
    annulations_precedentes: int = Field(..., ge=0, le=30, examples=[0])
    reservations_precedentes_non_annulees: int = Field(..., ge=0, le=100, examples=[0])
    type_chambre_reservee: Literal['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'L']
    modifications_reservation: int = Field(..., ge=0, le=30, examples=[0])
    type_depot: Literal['No Deposit', 'Non Refund', 'Refundable']
    jours_liste_attente: int = Field(..., ge=0, le=400, examples=[0])
    type_client: Literal['Contract', 'Group', 'Transient', 'Transient-Party']
    tarif_journalier_moyen: float = Field(..., ge=0, lt=1000, examples=[100.0])
    places_parking_requises: int = Field(..., ge=0, le=10, examples=[0])
    nombre_demandes_speciales: int = Field(..., ge=0, le=10, examples=[1])

    @model_validator(mode="after")
    def au_moins_un_client(self):
        # Une réservation sans aucun client est incohérente (écartée aussi au prétraitement)
        if self.nombre_adultes + self.nombre_enfants + self.nombre_bebes < 1:
            raise ValueError("Au moins un client (adulte, enfant ou bébé) est requis")
        return self


class PredictionResponse(BaseModel):
    class_id: int
    class_name: str
    probabilities: dict[str, float]


class BatchRequest(BaseModel):
    reservations: list[BookingFeatures] = Field(..., min_length=1, max_length=5000)


class BatchResponse(BaseModel):
    n: int
    probabilites_annulation: list[float]
