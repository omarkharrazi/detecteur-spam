"""Tests du nettoyage de texte (src/preprocessing.py)."""

from src.preprocessing import nettoyer_texte


def test_exemple_spam_de_reference():
    texte = "WINNER!! Claim your £1000 prize now: www.prix-gagnant.com or call 0800123456"
    attendu = "winner claim your devisetoken nombretoken prize now urltoken or call nombretoken"
    assert nettoyer_texte(texte) == attendu


def test_exemple_message_normal():
    texte = "Hey, are we still meeting at 6 for dinner tonight?"
    attendu = "hey are we still meeting at nombretoken for dinner tonight"
    assert nettoyer_texte(texte) == attendu


def test_texte_vide():
    assert nettoyer_texte("") == ""


def test_emojis_seuls_donnent_un_texte_vide():
    assert nettoyer_texte("😀😀😀") == ""


def test_accents_conserves():
    assert nettoyer_texte("Café ÉTÉ") == "café été"


def test_espaces_multiples_normalises():
    assert nettoyer_texte("  bonjour     tout   le monde  ") == "bonjour tout le monde"
