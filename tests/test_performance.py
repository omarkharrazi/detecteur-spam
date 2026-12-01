"""Test de performance (BNF1) : une prédiction s'affiche en moins de 2 secondes."""

import time

from src import predict


def test_prediction_en_moins_de_2_secondes_chargement_du_modele_compris(monkeypatch):
    monkeypatch.setattr(predict, "_modele", None)  # force le rechargement du modèle
    debut = time.perf_counter()
    predict.predire("Hey, are we still meeting at 6 for dinner tonight?")
    duree = time.perf_counter() - debut
    assert duree < 2, f"prédiction trop lente : {duree:.2f} s"
