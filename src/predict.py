"""Prédiction : validation du message, chargement du modèle et classification.

Les fonctions de ce module sont appelées par l'interface (app.py).
Elles correspondent au diagramme de séquence : valider(message) puis predire(message).

Test rapide (depuis la RACINE du projet, environnement virtuel activé) :
    python -m src.predict
"""

from pathlib import Path

import joblib

from src.preprocessing import nettoyer_texte

RACINE = Path(__file__).resolve().parent.parent
FICHIER_MODELE = RACINE / "models" / "model.joblib"

LONGUEUR_MAX = 1000  # nombre maximal de caractères accepté (scénario A2)

_modele = None  # le modèle est chargé une seule fois, puis gardé en mémoire


class MessageInvalideError(ValueError):
    """Le message saisi est vide ou trop long (scénarios A1 et A2)."""


class ModeleIndisponibleError(RuntimeError):
    """Le fichier du modèle est introuvable ou illisible (scénario E1)."""


def valider_message(message):
    """Vérifie le message saisi.

    Renvoie le message débarrassé des espaces de début et de fin,
    ou lève MessageInvalideError s'il est vide ou trop long.
    """
    if message is None or not str(message).strip():
        raise MessageInvalideError("Veuillez saisir un message.")
    message = str(message).strip()
    if len(message) > LONGUEUR_MAX:
        raise MessageInvalideError(
            f"Le message est trop long ({len(message)} caractères) : "
            f"la limite est de {LONGUEUR_MAX} caractères."
        )
    return message


def charger_modele():
    """Charge le modèle sauvegardé (une seule fois) et le renvoie."""
    global _modele
    if _modele is None:
        try:
            _modele = joblib.load(FICHIER_MODELE)
        except Exception as erreur:  # fichier absent, corrompu, etc.
            raise ModeleIndisponibleError(
                "Analyse momentanément indisponible."
            ) from erreur
    return _modele


def predire(message):
    """Classe un message en « spam » ou « légitime ».

    Renvoie un dictionnaire :
        "etiquette"  : "spam" ou "légitime"
        "confiance"  : probabilité de la classe prédite (entre 0 et 1)
        "proba_spam" : probabilité que le message soit un spam (entre 0 et 1)

    Lève MessageInvalideError ou ModeleIndisponibleError en cas de problème.
    """
    message = valider_message(message)
    modele = charger_modele()

    texte = nettoyer_texte(message)
    # predict_proba renvoie [[P(légitime), P(spam)]] : l'indice 1 est la classe spam
    proba_spam = float(modele.predict_proba([texte])[0][1])

    if proba_spam >= 0.5:
        etiquette, confiance = "spam", proba_spam
    else:
        etiquette, confiance = "légitime", 1 - proba_spam

    return {
        "etiquette": etiquette,
        "confiance": round(confiance, 4),
        "proba_spam": round(proba_spam, 4),
    }


if __name__ == "__main__":
    exemples = [
        "Congratulations! You have won a free £1000 gift card. Claim now at www.claim-prize.com",
        "Hey, are we still meeting at 6 for dinner tonight?",
        "",
    ]
    for exemple in exemples:
        try:
            print(repr(exemple[:50]), "->", predire(exemple))
        except (MessageInvalideError, ModeleIndisponibleError) as erreur:
            print(repr(exemple[:50]), "-> ERREUR :", erreur)
