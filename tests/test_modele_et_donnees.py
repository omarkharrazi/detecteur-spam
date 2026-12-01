"""Tests du modèle sauvegardé, de ses métriques (BNF2) et du jeu de données."""

import json
from pathlib import Path

import joblib
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
FICHIER_MODELE = RACINE / "models" / "model.joblib"
FICHIER_METRIQUES = RACINE / "models" / "metrics.json"
FICHIER_CSV = RACINE / "data" / "sms_spam.csv"


def charger_metriques():
    return json.loads(FICHIER_METRIQUES.read_text(encoding="utf-8"))


# ---------- Modèle ----------
def test_modele_est_un_pipeline_scikit_learn_uniquement():
    modele = joblib.load(FICHIER_MODELE)
    assert list(modele.named_steps) == ["tfidf", "clf"]
    assert type(modele).__module__.startswith("sklearn")
    for etape in modele.named_steps.values():
        assert type(etape).__module__.startswith("sklearn")


def test_modele_donne_deux_probabilites_qui_somment_a_un():
    modele = joblib.load(FICHIER_MODELE)
    probabilites = modele.predict_proba(["free prize call now"])[0]
    assert len(probabilites) == 2
    assert abs(sum(probabilites) - 1) < 1e-9


# ---------- Métriques ----------
def test_metriques_ont_la_structure_attendue():
    donnees = charger_metriques()
    assert set(donnees) == {"meilleur_modele", "resultats"}
    assert set(donnees["resultats"]) == {"Naive Bayes", "Régression logistique"}
    for valeurs in donnees["resultats"].values():
        assert set(valeurs) == {"accuracy", "precision", "recall", "f1", "matrice_confusion"}
        assert len(valeurs["matrice_confusion"]) == 2
        assert all(len(ligne) == 2 for ligne in valeurs["matrice_confusion"])


def test_meilleur_modele_a_le_meilleur_f1():
    donnees = charger_metriques()
    f1 = {nom: v["f1"] for nom, v in donnees["resultats"].items()}
    assert donnees["meilleur_modele"] == max(f1, key=f1.get)


def test_f1_spam_au_moins_0_90_BNF2():
    donnees = charger_metriques()
    assert donnees["resultats"][donnees["meilleur_modele"]]["f1"] >= 0.90


def test_les_deux_modeles_sont_evalues_sur_le_meme_jeu_de_test():
    totaux = {
        nom: sum(sum(ligne) for ligne in v["matrice_confusion"])
        for nom, v in charger_metriques()["resultats"].items()
    }
    assert len(set(totaux.values())) == 1


# ---------- Données ----------
def test_csv_a_les_bonnes_colonnes():
    assert list(pd.read_csv(FICHIER_CSV).columns) == ["label", "message"]


def test_csv_sans_valeur_manquante_ni_doublon():
    df = pd.read_csv(FICHIER_CSV)
    assert df.isna().sum().sum() == 0
    assert df.duplicated(subset="message").sum() == 0


def test_csv_etiquettes_valides_et_taille_raisonnable():
    df = pd.read_csv(FICHIER_CSV)
    assert set(df["label"]) == {"ham", "spam"}
    assert len(df) > 1000
