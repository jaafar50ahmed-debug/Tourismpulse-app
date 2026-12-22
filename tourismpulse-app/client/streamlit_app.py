"""TourismPulse — interface web de prédiction des annulations de réservations d'hôtel.

Deux modes de fonctionnement (automatique) :
  * TOURISMPULSE_API_URL défini  -> l'interface appelle l'API FastAPI (architecture client / serveur du TP 5) ;
  * sinon                        -> le modèle est chargé directement (un seul processus : idéal pour
                                    Streamlit Community Cloud ou Hugging Face Spaces).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.model import FEATURES, load_model, predict_proba_batch  # noqa: E402

API_URL = os.getenv("TOURISMPULSE_API_URL", "").rstrip("/")
SAMPLE_CSV = ROOT / "data" / "exemple_reservations.csv"

# ----------------------------------------------------------------------------- libellés (français -> valeur du modèle)
HOTEL = {"City Hotel": "City Hotel", "Resort Hotel": "Resort Hotel"}
MOIS = {"January": "Janvier", "February": "Février", "March": "Mars", "April": "Avril", "May": "Mai", "June": "Juin",
        "July": "Juillet", "August": "Août", "September": "Septembre", "October": "Octobre", "November": "Novembre",
        "December": "Décembre"}
REPAS = {"BB": "Petit-déj. (BB)", "HB": "Demi-pension (HB)", "FB": "Pension compl. (FB)",
         "SC": "Sans repas (SC)", "Undefined": "Non défini"}
SEGMENT = {"Online TA": "Agence en ligne", "Offline TA/TO": "Agence classique",
           "Groups": "Groupes", "Direct": "Direct", "Corporate": "Entreprise",
           "Complementary": "Offert", "Aviation": "Aviation"}
CANAL = {"TA/TO": "Agence / voyagiste", "Direct": "Direct", "Corporate": "Entreprise", "GDS": "GDS"}
DEPOT = {"No Deposit": "Sans dépôt", "Non Refund": "Non remboursable", "Refundable": "Remboursable"}
CLIENT = {"Transient": "Individuel", "Transient-Party": "Individuel groupé",
          "Contract": "Contrat", "Group": "Groupe"}
CHAMBRES = list("ABCDEFGHL")
PAYS = {"PRT": "Portugal", "GBR": "Royaume-Uni", "FRA": "France", "ESP": "Espagne", "DEU": "Allemagne", "ITA": "Italie",
        "IRL": "Irlande", "BEL": "Belgique", "BRA": "Brésil", "NLD": "Pays-Bas", "USA": "États-Unis", "CHE": "Suisse",
        "AUT": "Autriche", "SWE": "Suède", "CHN": "Chine", "POL": "Pologne", "ISR": "Israël", "RUS": "Russie",
        "NOR": "Norvège", "ROU": "Roumanie", "FIN": "Finlande", "DNK": "Danemark", "AUS": "Australie", "AGO": "Angola",
        "LUX": "Luxembourg", "MAR": "Maroc", "TUR": "Turquie", "HUN": "Hongrie", "ARG": "Argentine", "TUN": "Tunisie"}
AUTRE = "__autre__"
CATEGORIELLES = ["type_hotel", "mois_arrivee", "formule_repas", "pays_origine", "segment_marche",
                 "canal_distribution", "type_chambre_reservee", "type_depot", "type_client"]

DEFAULT = dict(type_hotel="City Hotel", delai_reservation_jours=60, mois_arrivee="July", nuits_weekend=1, nuits_semaine=2,
               nombre_adultes=2, nombre_enfants=0, nombre_bebes=0, formule_repas="BB", pays_origine="PRT",
               segment_marche="Online TA", canal_distribution="TA/TO", client_recurrent=False,
               annulations_precedentes=0, reservations_precedentes_non_annulees=0, type_chambre_reservee="A",
               modifications_reservation=0, type_depot="No Deposit", jours_liste_attente=0, type_client="Transient",
               tarif_journalier_moyen=100.0, places_parking_requises=0, nombre_demandes_speciales=1)
RISQUE = {**DEFAULT, "delai_reservation_jours": 180, "mois_arrivee": "May", "tarif_journalier_moyen": 120.0,
          "nombre_demandes_speciales": 0}
SUR = {**DEFAULT, "type_hotel": "Resort Hotel", "delai_reservation_jours": 10, "mois_arrivee": "January",
       "pays_origine": "FRA", "segment_marche": "Direct", "canal_distribution": "Direct", "tarif_journalier_moyen": 85.0,
       "nombre_demandes_speciales": 2}

# Performances mesurées sur le jeu de test (17 441 réservations) selon le seuil de décision
SEUILS = {0.30: (0.616, 0.810, 0.700), 0.35: (0.649, 0.760, 0.700), 0.40: (0.675, 0.715, 0.694),
          0.45: (0.704, 0.668, 0.685), 0.50: (0.734, 0.623, 0.674), 0.60: (0.786, 0.518, 0.625)}

# ----------------------------------------------------------------------------- page
st.set_page_config(page_title="TourismPulse", page_icon="🏨", layout="wide")
st.markdown("""
<style>
 .block-container {padding-top: 2.2rem; max-width: 1250px}
 .tp-card {border:1px solid #d9e2e0; border-radius:12px; padding:18px 20px; background:#f7fbfa}
 .tp-big {font-size:3rem; font-weight:700; line-height:1; margin:2px 0 6px 0}
 .tp-badge {display:inline-block; padding:3px 12px; border-radius:999px; color:#fff; font-weight:600; font-size:.9rem}
 .tp-small {font-size:.82rem; color:#6b7280}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement du modèle…")
def get_model():
    return load_model()


def proba_rows(df: pd.DataFrame) -> np.ndarray:
    """Probabilité d'annulation pour chaque ligne (via l'API ou directement)."""
    rows = df[FEATURES].to_dict("records")
    if API_URL:
        out: list[float] = []
        for i in range(0, len(rows), 1000):
            r = requests.post(f"{API_URL}/predict-batch", json={"reservations": rows[i:i + 1000]}, timeout=60)
            r.raise_for_status()
            out += r.json()["probabilites_annulation"]
        return np.array(out)
    return np.array(predict_proba_batch(get_model(), rows))


def niveau(p: float, seuil: float) -> str:
    return "Élevé" if p >= seuil else ("Modéré" if p >= 0.6 * seuil else "Faible")


COULEUR = {"Élevé": "#e76f51", "Modéré": "#d9a21b", "Faible": "#2a9d8f"}
ACTION = {
    "Élevé": "Demander un acompte ou une garantie par carte, envoyer un rappel de confirmation avant l'arrivée, "
             "et tenir compte de ce risque dans la gestion des disponibilités (surréservation limitée).",
    "Modéré": "Envoyer un message de confirmation et proposer un petit avantage (surclassement, repas) "
              "pour sécuriser la réservation.",
    "Faible": "Aucune action particulière : la réservation a de fortes chances d'être maintenue.",
}


def jauge(p: float, seuil: float) -> str:
    c = COULEUR[niveau(p, seuil)]
    return (f'<div style="position:relative;background:#e5e7eb;border-radius:8px;height:16px;margin-top:10px">'
            f'<div style="width:{p * 100:.1f}%;background:{c};height:16px;border-radius:8px"></div>'
            f'<div style="position:absolute;left:{seuil * 100:.0f}%;top:-5px;height:26px;border-left:2px dashed #264653"></div></div>'
            f'<div class="tp-small" style="margin-top:6px">Trait pointillé : seuil de décision ({seuil:.0%})</div>')


def indicateurs(v: dict) -> tuple[list[str], list[str]]:
    """Facteurs observés dans les données (règles issues de l'exploration, pas une explication du modèle)."""
    up, down = [], []
    d = v["delai_reservation_jours"]
    if d > 180: up.append("Réservation faite plus de 180 jours à l'avance (57 % d'annulations dans les données brutes)")
    elif d > 90: up.append("Réservation faite 90 à 180 jours à l'avance (45 % d'annulations)")
    elif d <= 30: down.append("Réservation faite moins de 30 jours à l'avance (19 % d'annulations)")
    if v["type_depot"] == "Non Refund": up.append("Dépôt non remboursable (cas très atypique dans ces données : 99 % d'annulations)")
    if v["segment_marche"] == "Groups": up.append("Segment « Groupes » (61 % d'annulations)")
    if v["segment_marche"] == "Direct": down.append("Réservation directe (15 % d'annulations)")
    if v["annulations_precedentes"] > 0: up.append("Le client a déjà annulé par le passé")
    if v["nombre_demandes_speciales"] == 0: up.append("Aucune demande spéciale (48 % d'annulations contre 22 % avec une demande)")
    else: down.append("Le client a formulé des demandes spéciales (signe d'engagement)")
    if v["places_parking_requises"] > 0: down.append("Place de parking demandée (aucune annulation observée dans les données)")
    if v["client_recurrent"]: down.append("Client récurrent")
    if v["modifications_reservation"] > 0: down.append("La réservation a déjà été modifiée (projet concret)")
    if v["type_hotel"] == "City Hotel": up.append("City Hotel (42 % d'annulations contre 28 % pour le Resort)")
    return up, down


# ----------------------------------------------------------------------------- barre latérale
with st.sidebar:
    st.markdown("## 🏨 TourismPulse")
    st.caption("Prédiction du risque d'annulation d'une réservation d'hôtel.")
    seuil = st.select_slider("Seuil de décision", options=list(SEUILS), value=0.50, format_func=lambda x: f"{x:.0%}",
                             help="Une réservation est signalée « à risque » si sa probabilité d'annulation atteint ce seuil.")
    pr, rc, f1 = SEUILS[seuil]
    st.markdown(f"**Performances mesurées à ce seuil** (jeu de test)\n\n- Précision : **{pr:.0%}**\n- Rappel : **{rc:.0%}**\n- F1 : **{f1:.2f}**")
    st.caption("Seuil bas : plus d'annulations détectées, mais plus de fausses alertes. "
               "À choisir selon le coût d'une chambre vide par rapport à celui d'une relance inutile.")
    st.divider()
    st.caption(f"Mode : {'API ' + API_URL if API_URL else 'modèle chargé directement'}")

st.title("Risque d'annulation d'une réservation")
tab1, tab2, tab3 = st.tabs(["🔍 Une réservation", "📄 Plusieurs réservations (CSV)", "📊 Le modèle"])

# ============================================================================= onglet 1
with tab1:
    for k, val in DEFAULT.items():
        st.session_state.setdefault(k, val)
    st.session_state.setdefault("pays_autre", "TUN")

    def charger(preset: dict):
        for k, val in preset.items():
            st.session_state[k] = val

    b1, b2, b3, _ = st.columns([1.2, 1.2, 1.2, 4])
    b1.button("Exemple à risque", on_click=charger, args=(RISQUE,), width="stretch")
    b2.button("Exemple sûr", on_click=charger, args=(SUR,), width="stretch")
    b3.button("Réinitialiser", on_click=charger, args=(DEFAULT,), width="stretch")

    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Séjour")
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Hôtel", list(HOTEL), format_func=HOTEL.get, key="type_hotel")
        c2.selectbox("Mois d'arrivée", list(MOIS), format_func=MOIS.get, key="mois_arrivee")
        c3.number_input("Délai de réservation (jours)", 0, 600, key="delai_reservation_jours",
                        help="Nombre de jours entre la réservation et l'arrivée.")
        c1.number_input("Nuits de week-end", 0, 20, key="nuits_weekend")
        c2.number_input("Nuits de semaine", 0, 50, key="nuits_semaine")
        c3.selectbox("Formule repas", list(REPAS), format_func=REPAS.get, key="formule_repas")

        st.subheader("Clients")
        c1, c2, c3, c4 = st.columns(4)
        c1.number_input("Adultes", 1, 10, key="nombre_adultes")
        c2.number_input("Enfants", 0, 10, key="nombre_enfants")
        c3.number_input("Bébés", 0, 10, key="nombre_bebes")
        c4.selectbox("Type de client", list(CLIENT), format_func=CLIENT.get, key="type_client")
        pays_opts = list(PAYS) + [AUTRE]
        c1.selectbox("Pays d'origine", pays_opts, key="pays_origine",
                     format_func=lambda c: "Autre pays…" if c == AUTRE else PAYS[c])
        if st.session_state["pays_origine"] == AUTRE:
            c2.text_input("Code pays (ISO, ex. TUN)", key="pays_autre", max_chars=3)
        c3.checkbox("Client récurrent", key="client_recurrent")
        c4.number_input("Annulations précédentes", 0, 30, key="annulations_precedentes")
        c4.number_input("Séjours précédents non annulés", 0, 100, key="reservations_precedentes_non_annulees")

        st.subheader("Réservation et tarif")
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Segment de marché", list(SEGMENT), format_func=SEGMENT.get, key="segment_marche")
        c2.selectbox("Canal de distribution", list(CANAL), format_func=CANAL.get, key="canal_distribution")
        c3.selectbox("Type de dépôt", list(DEPOT), format_func=DEPOT.get, key="type_depot")
        c1.number_input("Tarif journalier moyen (€)", 0.0, 999.0, step=5.0, key="tarif_journalier_moyen")
        c2.selectbox("Type de chambre réservée", CHAMBRES, key="type_chambre_reservee")
        c3.number_input("Modifications de la réservation", 0, 30, key="modifications_reservation")
        c1.number_input("Jours en liste d'attente", 0, 400, key="jours_liste_attente")
        c2.number_input("Places de parking demandées", 0, 10, key="places_parking_requises")
        c3.number_input("Demandes spéciales", 0, 10, key="nombre_demandes_speciales")

    valeurs = {k: st.session_state[k] for k in DEFAULT}
    if valeurs["pays_origine"] == AUTRE:
        valeurs["pays_origine"] = (st.session_state.get("pays_autre") or "Unknown").strip().upper() or "Unknown"
    valeurs["client_recurrent"] = int(bool(valeurs["client_recurrent"]))
    valeurs["tarif_journalier_moyen"] = float(valeurs["tarif_journalier_moyen"])

    with right:
        try:
            p = float(proba_rows(pd.DataFrame([valeurs]))[0])
        except Exception as e:  # API injoignable, réponse invalide…
            st.error(f"Impossible d'obtenir la prédiction : {e}")
            st.stop()
        niv = niveau(p, seuil)
        st.markdown(
            f'<div class="tp-card"><div class="tp-small">Probabilité d\'annulation</div>'
            f'<div class="tp-big" style="color:{COULEUR[niv]}">{p:.0%}</div>'
            f'<span class="tp-badge" style="background:{COULEUR[niv]}">Risque {niv.lower()}</span>'
            f'{jauge(p, seuil)}</div>', unsafe_allow_html=True)
        st.markdown("")
        verdict = "annulée" if p >= seuil else "maintenue"
        st.markdown(f"**Prédiction au seuil de {seuil:.0%} : réservation {verdict}.**")
        st.info(f"**Action suggérée.** {ACTION[niv]}")
        up, down = indicateurs(valeurs)
        if up:
            st.markdown("**Facteurs qui augmentent le risque**")
            for t in up: st.markdown(f"- 🔺 {t}")
        if down:
            st.markdown("**Facteurs qui le réduisent**")
            for t in down: st.markdown(f"- 🔻 {t}")
        st.caption("Les pourcentages cités viennent de l'exploration des données brutes ; ils illustrent les tendances, "
                   "ils n'expliquent pas le calcul exact du modèle. Outil d'aide à la décision, pas une certitude.")

# ============================================================================= onglet 2
with tab2:
    st.markdown("Importez un fichier CSV de réservations : l'application calcule le risque d'annulation de chaque ligne, "
                "les classe du plus risqué au moins risqué et permet de télécharger le résultat.")
    with st.expander("Colonnes attendues (noms exacts)"):
        st.code(", ".join(FEATURES), language="text")
        st.caption("Les autres colonnes sont ignorées. Si la colonne `reservation_annulee` est présente, "
                   "l'application compare la prédiction à la réalité.")
    up_col, ex_col = st.columns([3, 1])
    fichier = up_col.file_uploader("Fichier CSV", type=["csv"], label_visibility="collapsed")
    usage = ex_col.button("Utiliser le fichier d'exemple", width="stretch",
                          help="400 réservations tirées du jeu de test : le modèle ne les a jamais vues à l'entraînement.")
    if usage:
        st.session_state["batch_source"] = "exemple"
    if fichier is not None:
        st.session_state["batch_source"] = "upload"

    source = st.session_state.get("batch_source")
    df_in = None
    if source == "exemple":
        df_in = pd.read_csv(SAMPLE_CSV)
        st.caption("Fichier d'exemple : `data/exemple_reservations.csv`")
    elif source == "upload" and fichier is not None:
        try:
            df_in = pd.read_csv(fichier, sep=None, engine="python", encoding="utf-8-sig")
        except Exception as e:
            st.error(f"Lecture du fichier impossible : {e}")

    if df_in is not None:
        manquantes = [c for c in FEATURES if c not in df_in.columns]
        if manquantes:
            st.error("Colonnes manquantes : " + ", ".join(manquantes))
        elif len(df_in) > 20000:
            st.error("Fichier trop volumineux (20 000 lignes maximum).")
        else:
            d = df_in.copy()
            d["nombre_enfants"] = pd.to_numeric(d["nombre_enfants"], errors="coerce").fillna(0)
            d["pays_origine"] = d["pays_origine"].fillna("Unknown").astype(str)
            num = [c for c in FEATURES if c not in CATEGORIELLES]
            d[num] = d[num].apply(pd.to_numeric, errors="coerce")
            invalides = d[FEATURES].isna().any(axis=1)
            if invalides.any():
                st.warning(f"{int(invalides.sum())} ligne(s) contiennent des valeurs manquantes ou illisibles : elles sont ignorées.")
            d = d[~invalides]
            if d.empty:
                st.error("Aucune ligne exploitable.")
            else:
                try:
                    probas = proba_rows(d)
                except requests.HTTPError as e:
                    detail = ""
                    try: detail = e.response.json().get("detail", "")
                    except Exception: pass
                    st.error(f"L'API a refusé les données (valeurs hors limites ou modalités inconnues) : {detail}")
                    st.stop()
                except Exception as e:
                    st.error(f"Erreur de prédiction : {e}")
                    st.stop()
                res = d.copy()
                res.insert(0, "probabilite_annulation", np.round(probas * 100, 1))
                res.insert(1, "niveau_risque", [niveau(p, seuil) for p in probas])
                res.insert(2, "alerte", probas >= seuil)
                res = res.sort_values("probabilite_annulation", ascending=False)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Réservations analysées", f"{len(res):,}".replace(",", " "))
                m2.metric("Alertes (risque ≥ seuil)", int(res["alerte"].sum()), f"{res['alerte'].mean():.0%} du total", delta_color="off")
                m3.metric("Risque moyen", f"{probas.mean():.0%}")
                m4.metric("Risque élevé / modéré / faible",
                          " / ".join(str(int((res['niveau_risque'] == n).sum())) for n in ("Élevé", "Modéré", "Faible")))

                bins = pd.cut(res["probabilite_annulation"], bins=list(range(0, 101, 10)), include_lowest=True)
                histo = bins.value_counts().sort_index()
                histo.index = [f"{int(i.left) if i.left > 0 else 0}-{int(i.right)} %" for i in histo.index]
                st.markdown("**Répartition des risques**")
                st.bar_chart(histo, color="#2a9d8f", height=220)

                if "reservation_annulee" in res.columns:
                    y = res["reservation_annulee"].astype(int)
                    pred = res["alerte"].astype(int)
                    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
                    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
                    st.markdown("**Contrôle sur données étiquetées** (colonne `reservation_annulee` présente)")
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Accuracy", f"{(tp + tn) / len(y):.1%}")
                    k2.metric("Précision", f"{tp / (tp + fp):.1%}" if tp + fp else "—")
                    k3.metric("Rappel", f"{tp / (tp + fn):.1%}" if tp + fn else "—")
                    k4.metric("Annulations détectées", f"{tp} sur {tp + fn}")

                st.markdown("**Réservations classées par risque décroissant**")
                st.dataframe(res, hide_index=True, width="stretch", height=380, column_config={
                    "probabilite_annulation": st.column_config.ProgressColumn(
                        "Risque d'annulation (%)", min_value=0, max_value=100, format="%.1f"),
                    "niveau_risque": "Niveau", "alerte": st.column_config.CheckboxColumn("Alerte")})
                st.download_button("⬇️ Télécharger les résultats (CSV)", res.to_csv(index=False).encode("utf-8-sig"),
                                   "reservations_scorees.csv", "text/csv")
    else:
        st.info("Importez un fichier ou utilisez le fichier d'exemple pour démarrer.")

# ============================================================================= onglet 3
with tab3:
    st.markdown("### Modèle utilisé")
    st.markdown("**Gradient Boosting** (HistGradientBoosting de scikit-learn) optimisé par `RandomizedSearchCV`, "
                "intégré dans un Pipeline (encodage + normalisation + classifieur). Entraîné sur **69 761 réservations**, "
                "évalué sur **17 441 réservations jamais vues**.")
    a, b, c, d_, e = st.columns(5)
    a.metric("Accuracy", "83,4 %"); b.metric("Précision", "73,4 %"); c.metric("Rappel", "62,3 %")
    d_.metric("F1", "67,4 %"); e.metric("AUC-ROC", "89,6 %")
    st.caption("Au seuil standard de 50 %. Référence : prédire toujours « maintenue » donnerait 72,5 % d'accuracy sur ces données.")

    st.markdown("### Effet du seuil de décision")
    tab_seuils = pd.DataFrame([{"Seuil": f"{s:.0%}", "Précision": f"{v[0]:.1%}", "Rappel": f"{v[1]:.1%}", "F1": f"{v[2]:.3f}"}
                               for s, v in SEUILS.items()])
    st.dataframe(tab_seuils, hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Variables les plus influentes")
        st.image(str(ROOT / "assets" / "c29_1.png"), width="stretch")
    with c2:
        st.markdown("### Matrice de confusion (seuil 50 %)")
        st.image(str(ROOT / "assets" / "conf.png"), width="stretch")

    st.markdown("### Limites à connaître")
    st.markdown(
        "- Données de **deux hôtels portugais**, arrivées de **2015 à 2017** : les comportements actuels ou d'autres marchés peuvent différer.\n"
        "- Environ **4 annulations sur 10 ne sont pas détectées** au seuil de 50 % : baisser le seuil améliore le rappel au prix de fausses alertes.\n"
        "- Le **pays d'origine** est une variable influente : son usage dans une décision commerciale réelle doit être encadré.\n"
        "- L'outil est une **aide à la décision** : une probabilité n'est pas une certitude.")
