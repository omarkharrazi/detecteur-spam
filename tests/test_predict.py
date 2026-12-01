"""Tests du module de prédiction (src/predict.py) : scénarios A1, A2, E1 et cas limites."""

import pytest

from src import predict

SPAM_EVIDENT = "Congratulations! You have won a free £1000 gift card. Claim now at www.claim-prize.com"
MESSAGE_NORMAL = "Hey, are we still meeting at 6 for dinner tonight?"


# ---------- Validation (scénarios A1 et A2) ----------
@pytest.mark.parametrize("message", ["", "   ", "\n\t", None])
def test_message_vide_refuse(message):
    with pytest.raises(predict.MessageInvalideError) as erreur:
        predict.valider_message(message)
    assert str(erreur.value) == "Veuillez saisir un message."


def test_message_de_1000_caracteres_accepte():
    assert len(predict.valider_message("a" * 1000)) == 1000


def test_message_de_1001_caracteres_refuse():
    with pytest.raises(predict.MessageInvalideError) as erreur:
        predict.valider_message("a" * 1001)
    assert str(erreur.value) == (
        "Le message est trop long (1001 caractères) : la limite est de 1000 caractères."
    )


def test_espaces_de_debut_et_de_fin_retires():
    assert predict.valider_message("  bonjour  ") == "bonjour"


# ---------- Prédiction ----------
def test_resultat_a_les_bonnes_cles_et_valeurs():
    resultat = predict.predire(MESSAGE_NORMAL)
    assert set(resultat) == {"etiquette", "confiance", "proba_spam"}
    assert resultat["etiquette"] in ("spam", "légitime")
    assert 0.5 <= resultat["confiance"] <= 1
    assert 0 <= resultat["proba_spam"] <= 1


@pytest.mark.parametrize("message", [SPAM_EVIDENT, MESSAGE_NORMAL])
def test_etiquette_coherente_avec_la_probabilite(message):
    resultat = predict.predire(message)
    attendue = "spam" if resultat["proba_spam"] >= 0.5 else "légitime"
    assert resultat["etiquette"] == attendue


def test_spam_evident_detecte():
    assert predict.predire(SPAM_EVIDENT)["etiquette"] == "spam"


def test_message_normal_reconnu_comme_legitime():
    assert predict.predire(MESSAGE_NORMAL)["etiquette"] == "légitime"


@pytest.mark.parametrize("message", ["😀😀😀", "!!!???", "12345", "é" * 50])
def test_messages_atypiques_ne_font_pas_planter(message):
    assert predict.predire(message)["etiquette"] in ("spam", "légitime")


def test_predire_leve_l_erreur_A1_pour_un_message_vide():
    with pytest.raises(predict.MessageInvalideError):
        predict.predire("")


# ---------- Modèle indisponible (scénario E1) ----------
def test_modele_introuvable_leve_l_erreur_E1(monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "FICHIER_MODELE", tmp_path / "absent.joblib")
    monkeypatch.setattr(predict, "_modele", None)
    with pytest.raises(predict.ModeleIndisponibleError) as erreur:
        predict.predire(MESSAGE_NORMAL)
    assert str(erreur.value) == "Analyse momentanément indisponible."


def test_modele_corrompu_leve_l_erreur_E1(monkeypatch, tmp_path):
    fichier = tmp_path / "corrompu.joblib"
    fichier.write_bytes(b"ceci n'est pas un modele")
    monkeypatch.setattr(predict, "FICHIER_MODELE", fichier)
    monkeypatch.setattr(predict, "_modele", None)
    with pytest.raises(predict.ModeleIndisponibleError):
        predict.predire(MESSAGE_NORMAL)
