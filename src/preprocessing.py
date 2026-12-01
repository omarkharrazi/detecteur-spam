"""Nettoyage du texte des messages.

Cette fonction est utilisée à l'entraînement (train.py) ET à la prédiction (predict.py) :
il est indispensable de traiter les nouveaux messages exactement comme les messages
sur lesquels le modèle a appris.
"""

import re

MOTIF_URL = re.compile(r"(https?://\S+|www\.\S+)")
MOTIF_DEVISE = re.compile(r"[£$€]")
MOTIF_NOMBRE = re.compile(r"\d+")
MOTIF_NON_LETTRE = re.compile(r"[^a-zà-ÿ ]")
MOTIF_ESPACES = re.compile(r"\s+")


def nettoyer_texte(texte):
    """Renvoie le texte nettoyé.

    Étapes : minuscules ; liens, symboles monétaires et nombres remplacés par un
    mot-clé (ce sont de bons indices de spam) ; suppression de la ponctuation ;
    normalisation des espaces.
    """
    texte = str(texte).lower()
    texte = MOTIF_URL.sub(" urltoken ", texte)
    texte = MOTIF_DEVISE.sub(" devisetoken ", texte)
    texte = MOTIF_NOMBRE.sub(" nombretoken ", texte)
    texte = MOTIF_NON_LETTRE.sub(" ", texte)
    return MOTIF_ESPACES.sub(" ", texte).strip()


if __name__ == "__main__":
    exemple = "WINNER!! Claim your £1000 prize now: www.prix-gagnant.com or call 0800123456"
    print("Avant :", exemple)
    print("Après :", nettoyer_texte(exemple))
