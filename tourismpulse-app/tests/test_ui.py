"""Tests de l'interface Streamlit (sans navigateur) avec streamlit.testing."""
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "client" / "streamlit_app.py")


def pct(at):
    """Probabilité affichée dans la carte de résultat (en %)."""
    carte = next(m.value for m in at.markdown if "tp-card" in m.value and "tp-big" in m.value and "<style>" not in m.value)
    return int(re.search(r'tp-big"[^>]*>(\d+)%', carte).group(1))


def clic(at, libelle):
    next(b for b in at.button if b.label == libelle).click().run()


@pytest.fixture()
def at():
    return AppTest.from_file(APP, default_timeout=90).run()


def test_demarrage_sans_erreur(at):
    assert not at.exception and not at.error
    assert at.title[0].value.startswith("Risque d'annulation")


def test_exemple_risque_superieur_a_exemple_sur(at):
    clic(at, "Exemple à risque"); risque = pct(at)
    clic(at, "Exemple sûr"); sur = pct(at)
    assert not at.exception
    assert risque > sur and risque >= 50 and sur < 30


def test_seuil_change_la_prediction(at):
    clic(at, "Exemple à risque")
    at.sidebar.select_slider[0].set_value(0.60).run()
    assert any("seuil de 60%" in m.value for m in at.markdown)


def test_pays_autre(at):
    at.selectbox(key="pays_origine").set_value("__autre__").run()
    at.text_input(key="pays_autre").set_value("TUN").run()
    assert not at.exception and not at.error


def test_fichier_exemple_par_lot(at):
    clic(at, "Utiliser le fichier d'exemple")
    assert not at.exception and not at.error
    valeurs = {m.label: m.value for m in at.metric}
    assert valeurs["Réservations analysées"] == "400"
    assert "Accuracy" in valeurs          # contrôle sur données étiquetées
    acc = float(valeurs["Accuracy"].replace("%", "").replace(",", "."))
    assert acc > 70
