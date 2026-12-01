"""Interface web du détecteur de spam SMS (Streamlit).

Deux onglets :
- « Analyser un message » : saisie, analyse, verdict et score de confiance (BF1 à BF3) ;
- « Performances du modèle » : métriques et matrice de confusion (BF4).

Lancement (depuis la RACINE du projet, environnement virtuel activé) :
    streamlit run app.py

Aucun message saisi n'est enregistré ni consigné (exigence BNF4).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.predict import MessageInvalideError, ModeleIndisponibleError, predire

FICHIER_METRIQUES = Path(__file__).resolve().parent / "models" / "metrics.json"


def formater_pourcentage(valeur):
    """Met en forme une proportion (0 à 1) en pourcentage français : 0.9754 -> « 97,5 % »."""
    return f"{valeur * 100:.1f}".replace(".", ",") + " %"


def afficher_resultat(resultat):
    """Affiche le verdict (spam ou légitime) et le score de confiance."""
    if resultat["etiquette"] == "spam":
        st.error("Ce message est un SPAM")
    else:
        st.success("Ce message est LÉGITIME")
    st.metric("Score de confiance", formater_pourcentage(resultat["confiance"]))
    st.progress(resultat["confiance"])


def charger_metriques():
    """Lit models/metrics.json ; renvoie None si le fichier est absent ou illisible."""
    try:
        with open(FICHIER_METRIQUES, encoding="utf-8") as fichier:
            return json.load(fichier)
    except (OSError, json.JSONDecodeError):
        return None


def tracer_matrice_confusion(matrice):
    """Dessine la matrice de confusion [[VN, FP], [FN, VP]] et renvoie la figure."""
    etiquettes = ["légitime", "spam"]
    figure, axe = plt.subplots(figsize=(4, 3.5))
    axe.imshow(matrice, cmap="Blues")
    axe.set_xticks([0, 1], labels=etiquettes)
    axe.set_yticks([0, 1], labels=etiquettes)
    axe.set_xlabel("Prédiction du modèle")
    axe.set_ylabel("Réalité")
    seuil = max(max(ligne) for ligne in matrice) / 2
    for i in range(2):
        for j in range(2):
            couleur = "white" if matrice[i][j] > seuil else "black"
            axe.text(j, i, matrice[i][j], ha="center", va="center", color=couleur)
    figure.tight_layout()
    return figure


def onglet_analyse():
    """Contenu de l'onglet « Analyser un message »."""
    message = st.text_area("Saisissez un message", height=150)
    if st.button("Analyser"):
        try:
            resultat = predire(message)
        except (MessageInvalideError, ModeleIndisponibleError) as erreur:
            st.error(str(erreur))
        else:
            afficher_resultat(resultat)


def onglet_performances():
    """Contenu de l'onglet « Performances du modèle »."""
    metriques = charger_metriques()
    if metriques is None:
        st.warning("Métriques indisponibles : lancez l'entraînement.")
        return

    meilleur = metriques["meilleur_modele"]
    lignes = []
    for nom, valeurs in metriques["resultats"].items():
        lignes.append({
            "Modèle": nom + (" (utilisé)" if nom == meilleur else ""),
            "Accuracy": formater_pourcentage(valeurs["accuracy"]),
            "Précision": formater_pourcentage(valeurs["precision"]),
            "Rappel": formater_pourcentage(valeurs["recall"]),
            "F1-score": formater_pourcentage(valeurs["f1"]),
        })
    st.dataframe(pd.DataFrame(lignes), hide_index=True)
    st.caption(
        "Précision, rappel et F1-score concernent la classe « spam », "
        "mesurés sur des messages que le modèle n'a jamais vus."
    )

    st.subheader(f"Matrice de confusion : {meilleur}")
    figure = tracer_matrice_confusion(metriques["resultats"][meilleur]["matrice_confusion"])
    st.pyplot(figure)
    plt.close(figure)

    st.markdown(
        "- **Précision** : parmi les messages annoncés comme spam, la part qui en sont vraiment.\n"
        "- **Rappel** : parmi les vrais spams, la part que le modèle a détectée.\n"
        "- **F1-score** : un seul chiffre qui combine la précision et le rappel."
    )


st.set_page_config(page_title="Détecteur de spam SMS", page_icon="📩")
st.title("Détecteur de spam SMS")
st.write(
    "Saisissez un message pour savoir s'il s'agit d'un spam ou d'un message légitime. "
    "Le modèle a été entraîné sur des messages en anglais."
)

tab_analyse, tab_performances = st.tabs(["Analyser un message", "Performances du modèle"])
with tab_analyse:
    onglet_analyse()
with tab_performances:
    onglet_performances()
