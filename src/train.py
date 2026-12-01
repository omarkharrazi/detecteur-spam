"""Entraînement et évaluation des modèles (phases CRISP-DM : modélisation et évaluation).

Ce script :
1. charge data/sms_spam.csv et nettoie les textes ;
2. découpe les données en un jeu d'entraînement (80 %) et un jeu de test (20 %) ;
3. entraîne deux modèles (Naive Bayes et régression logistique) précédés de TF-IDF ;
4. les évalue sur le jeu de test (précision, rappel, F1-score, matrice de confusion) ;
5. sauvegarde le meilleur modèle (models/model.joblib) et les métriques (models/metrics.json).

Utilisation (depuis la RACINE du projet, environnement virtuel activé) :
    python -m src.train
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocessing import nettoyer_texte

RACINE = Path(__file__).resolve().parent.parent
FICHIER_CSV = RACINE / "data" / "sms_spam.csv"
FICHIER_MODELE = RACINE / "models" / "model.joblib"
FICHIER_METRIQUES = RACINE / "models" / "metrics.json"

GRAINE = 42  # fixe le hasard : le découpage et les résultats sont reproductibles


def charger_donnees():
    """Charge le CSV, nettoie les textes et encode l'étiquette (1 = spam, 0 = légitime)."""
    df = pd.read_csv(FICHIER_CSV)
    df["texte_propre"] = df["message"].apply(nettoyer_texte)
    df["cible"] = (df["label"] == "spam").astype(int)
    return df


def construire_modeles():
    """Renvoie les deux modèles à comparer.

    Chaque modèle est un Pipeline : le vectoriseur TF-IDF transforme le texte en
    nombres, puis le classifieur prédit la classe. Comme le TF-IDF est dans le
    pipeline, il n'apprend son vocabulaire que sur les données d'entraînement.
    """
    return {
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ("clf", MultinomialNB(alpha=0.1)),
        ]),
        "Régression logistique": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            # class_weight="balanced" compense le fait qu'il y a moins de spams
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
    }


def calculer_metriques(y_vrai, y_predit):
    """Calcule les métriques pour la classe « spam » (étiquette 1)."""
    return {
        "accuracy": round(accuracy_score(y_vrai, y_predit), 4),
        "precision": round(precision_score(y_vrai, y_predit), 4),
        "recall": round(recall_score(y_vrai, y_predit), 4),
        "f1": round(f1_score(y_vrai, y_predit), 4),
        # Format : [[vrais négatifs, faux positifs], [faux négatifs, vrais positifs]]
        "matrice_confusion": confusion_matrix(y_vrai, y_predit).tolist(),
    }


def entrainer(afficher=True):
    """Entraîne et compare les modèles, sauvegarde le meilleur, renvoie les résultats."""
    df = charger_donnees()

    # stratify=... garde la même proportion de spams dans l'entraînement et dans le test
    X_train, X_test, y_train, y_test = train_test_split(
        df["texte_propre"],
        df["cible"],
        test_size=0.2,
        stratify=df["cible"],
        random_state=GRAINE,
    )
    if afficher:
        print(f"Entraînement : {len(X_train)} messages | Test : {len(X_test)} messages")

    resultats = {}
    modeles_entraines = {}
    for nom, modele in construire_modeles().items():
        modele.fit(X_train, y_train)
        predictions = modele.predict(X_test)
        resultats[nom] = calculer_metriques(y_test, predictions)
        modeles_entraines[nom] = modele

        if afficher:
            print(f"\n=== {nom} ===")
            print(classification_report(
                y_test, predictions, target_names=["légitime", "spam"], digits=3
            ))
            print("Matrice de confusion [[VN, FP], [FN, VP]] :")
            print(resultats[nom]["matrice_confusion"])

    # Le meilleur modèle est celui qui a le meilleur F1-score sur la classe « spam »
    meilleur = max(resultats, key=lambda nom: resultats[nom]["f1"])

    FICHIER_MODELE.parent.mkdir(exist_ok=True)
    joblib.dump(modeles_entraines[meilleur], FICHIER_MODELE)
    with open(FICHIER_METRIQUES, "w", encoding="utf-8") as f:
        json.dump(
            {"meilleur_modele": meilleur, "resultats": resultats},
            f, ensure_ascii=False, indent=2,
        )

    if afficher:
        print(f"\nMeilleur modèle (F1 sur la classe spam) : {meilleur}")
        print("Modèle sauvegardé :", FICHIER_MODELE)
        print("Métriques sauvegardées :", FICHIER_METRIQUES)
    return {"meilleur_modele": meilleur, "resultats": resultats}


if __name__ == "__main__":
    entrainer()
