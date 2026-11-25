"""Préparation du jeu de données (phases CRISP-DM : compréhension et préparation des données).

Ce script :
1. lit le fichier brut data/SMSSpamCollection (étiquette, tabulation, texte) ;
2. affiche quelques statistiques d'exploration ;
3. nettoie les données ;
4. écrit le résultat dans data/sms_spam.csv (colonnes : label, message).

Utilisation (depuis la racine du projet, environnement virtuel activé) :
    python src/prepare_data.py
"""

import csv
from pathlib import Path

import pandas as pd

# Chemins construits à partir de l'emplacement de ce fichier,
# pour que le script marche quel que soit le dossier depuis lequel on le lance.
RACINE = Path(__file__).resolve().parent.parent
FICHIER_BRUT = RACINE / "data" / "SMSSpamCollection"
FICHIER_CSV = RACINE / "data" / "sms_spam.csv"


def charger_donnees_brutes():
    """Lit le fichier brut et renvoie un DataFrame (colonnes : label, message)."""
    return pd.read_csv(
        FICHIER_BRUT,
        sep="\t",                  # les deux colonnes sont séparées par une tabulation
        header=None,               # le fichier n'a pas de ligne d'en-tête
        names=["label", "message"],
        quoting=csv.QUOTE_NONE,    # ne pas interpréter les guillemets présents dans les SMS
        encoding="utf-8",
    )


def explorer(df):
    """Affiche des statistiques pour comprendre les données."""
    print("=== Exploration ===")
    print("Nombre de messages :", len(df))

    print("\nRépartition des classes (effectifs) :")
    print(df["label"].value_counts())

    print("\nRépartition des classes (proportions) :")
    print(df["label"].value_counts(normalize=True).round(3))

    print("\nLongueur moyenne d'un message (en caractères), par classe :")
    longueurs = df["message"].str.len()
    print(longueurs.groupby(df["label"]).mean().round(1))

    print("\nValeurs manquantes par colonne :")
    print(df.isna().sum())

    print("\nMessages en double :", df.duplicated(subset="message").sum())


def nettoyer(df):
    """Supprime les lignes inutilisables et les doublons, renvoie un nouveau DataFrame."""
    avant = len(df)
    df = df.dropna().copy()
    df["message"] = df["message"].str.strip()
    df = df[df["message"] != ""]
    # Un même message présent à la fois dans l'entraînement et dans le test
    # fausserait l'évaluation : on ne garde qu'un exemplaire de chaque texte.
    df = df.drop_duplicates(subset="message")
    print(f"\n=== Nettoyage ===\n{avant} messages -> {len(df)} messages")
    return df


def main():
    donnees = charger_donnees_brutes()
    explorer(donnees)

    propres = nettoyer(donnees)
    print("\nRépartition après nettoyage :")
    print(propres["label"].value_counts())

    propres[["label", "message"]].to_csv(FICHIER_CSV, index=False)
    print("\nFichier créé :", FICHIER_CSV)


if __name__ == "__main__":
    main()
