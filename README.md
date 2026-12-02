# Détecteur de spam SMS

Application web qui indique si un message texte (SMS) est un **spam** ou un message **légitime**, avec un score de confiance. Un modèle d'apprentissage automatique (scikit-learn) apprend à reconnaître les spams à partir d'environ 5 000 messages étiquetés ; l'interface est réalisée avec Streamlit.

**Application en ligne :** https://detecteur-spam-vdddsmynbplbd5g7kzvhqq.streamlit.app/

> Projet réalisé dans le cadre du mini-projet de la matière « Outils de travail collaboratif (Génie logiciel et Données) », ISI – Université Tunis El Manar, classe L2-CS, année universitaire 2026/2027. Enseignante : Dr Zakia Zouaghia.

## Fonctionnalités

- Saisie d'un message et classification en « spam » ou « légitime » (BF1, BF2).
- Affichage du score de confiance de la prédiction (BF3).
- Onglet « Performances du modèle » : précision, rappel, F1-score et matrice de confusion (BF4).
- Messages vides ou trop longs (plus de 1000 caractères) refusés avec un message d'erreur clair ; aucun message saisi n'est enregistré.

## Comment ça marche

1. **Données** : le jeu public *SMS Spam Collection* (UCI) contient 5 574 messages anglais étiquetés « ham » (légitime) ou « spam ». Après suppression des doublons, il en reste 5 160.
2. **Nettoyage** : minuscules, suppression de la ponctuation, liens, nombres et symboles monétaires remplacés par des mots-clés.
3. **Représentation** : chaque message devient un vecteur de nombres grâce à TF-IDF.
4. **Apprentissage** : deux modèles sont comparés, Naive Bayes et régression logistique, sur 80 % des messages (4 128) ; le meilleur d'après le F1-score sur la classe spam est sauvegardé (`models/model.joblib`).
5. **Évaluation** : sur les 20 % restants (1 032 messages que le modèle n'a jamais vus).
6. **Utilisation** : l'application charge le modèle sauvegardé et classe les nouveaux messages.

## Résultats

Mesures sur la classe « spam », sur 1 032 messages de test (904 légitimes et 128 spams) :

| Modèle | Accuracy | Précision | Rappel | F1-score |
|---|---|---|---|---|
| **Naive Bayes** (retenu) | 98,6 % | 97,5 % | 91,4 % | **94,4 %** |
| Régression logistique | 98,4 % | 92,4 % | 94,5 % | 93,4 % |

Matrice de confusion de Naive Bayes : 901 légitimes bien classés, 3 légitimes pris pour des spams, 11 spams non détectés, 117 spams détectés. L'objectif fixé (F1-score supérieur ou égal à 0,90) est atteint.

## Technologies

| Besoin | Choix |
|---|---|
| Langage | Python 3.13 |
| Données | pandas |
| Apprentissage automatique | scikit-learn (TF-IDF, Naive Bayes, régression logistique) |
| Sauvegarde du modèle | joblib |
| Graphiques | matplotlib |
| Interface web | Streamlit |
| Tests | pytest |
| Versionnage et déploiement | Git, GitHub, Streamlit Community Cloud |

## Installation et lancement

Prérequis : Python 3 et Git.

```bash
git clone https://github.com/omarkharrazi/detecteur-spam.git
cd detecteur-spam

# Environnement virtuel
py -m venv venv                 # Windows (sous Linux/macOS : python3 -m venv venv)
venv\Scripts\activate           # Windows (sous Linux/macOS : source venv/bin/activate)

# Dépendances
python -m pip install -r requirements.txt

# Lancer l'application
python -m streamlit run app.py
```

L'application s'ouvre sur `http://localhost:8501`.

## Tests

```bash
python -m pytest -q
```

La suite contient 35 tests : nettoyage du texte, validation des messages (vide, 1000 et 1001 caractères), prédiction, modèle manquant ou corrompu, qualité du modèle (F1-score supérieur ou égal à 0,90), cohérence du jeu de données et temps de réponse inférieur à 2 secondes.

## Réentraîner le modèle

Le modèle fourni (`models/model.joblib`) est déjà entraîné. Pour refaire toute la chaîne, depuis la racine du projet :

```bash
python -m src.prepare_data      # nettoie data/SMSSpamCollection -> data/sms_spam.csv
python -m src.train             # entraîne, évalue, sauvegarde models/model.joblib et models/metrics.json
```

## Organisation du dépôt

```
detecteur-spam/
├── app.py                      # interface Streamlit
├── requirements.txt            # dépendances (versions fixées)
├── pytest.ini
├── src/
│   ├── prepare_data.py         # lecture, exploration et nettoyage du jeu de données
│   ├── preprocessing.py        # nettoyage du texte d'un message
│   ├── train.py                # entraînement, évaluation, sauvegarde du modèle
│   └── predict.py              # validation du message et prédiction
├── data/
│   ├── SMSSpamCollection       # données brutes (UCI)
│   └── sms_spam.csv            # données nettoyées
├── models/
│   ├── model.joblib            # modèle entraîné
│   └── metrics.json            # métriques affichées par l'application
└── tests/                      # tests automatiques (pytest)
```

## Méthodologie

Le projet suit la méthodologie **CRISP-DM**, adaptée aux projets de science des données et itérative : compréhension du besoin (cahier des charges, conception UML), compréhension et préparation des données, modélisation, évaluation, déploiement. Le code est versionné avec Git et publié sur GitHub.

## Limites et perspectives

- Le jeu de données est en anglais : le modèle n'est fiable que pour des messages en anglais. Une extension au français et à l'arabe est une évolution naturelle.
- Les résultats proviennent d'un seul découpage entraînement/test ; une validation croisée donnerait une estimation plus robuste.
- Les spams sont en moyenne deux fois plus longs que les messages légitimes : la longueur du message pourrait devenir une variable supplémentaire.
- Fonctionnalités prévues dans le cahier des charges mais non réalisées : exemples prédéfinis, import d'un fichier CSV, espace administrateur (ré-entraînement et comparaison des modèles).

## Données

SMS Spam Collection, UCI Machine Learning Repository : https://archive.ics.uci.edu/dataset/228/sms+spam+collection
