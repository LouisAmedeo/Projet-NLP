# SkillMatch — Cartographie sémantique des compétences

Projet ECE ING5 Data & IA (NLP) : **analyse sémantique et système intelligent de recommandation contextuelle**.

SkillMatch collecte, au moyen d'un questionnaire, le parcours d'un candidat **en langage naturel**, en analyse le *sens* avec des embeddings (SBERT, TF-IDF, fastText), mesure la couverture de 40 compétences réparties en 8 blocs, puis recommande les **3 métiers de la Data & de l'IA les plus adaptés**, avec une explication fondée sur les phrases de l'utilisateur.

## Équipe

- Arthur Benatar — données, modèles, prétraitement, notebook
- Louis Amedeo — encodeurs, évaluation
- Othmane Aifoute — scoring, pipeline, explications, visualisation, stockage
- Antoine Ferrer — bonus LLM/RAG, application Streamlit

## Organisation

Une branche et une pull request par partie, relue par au moins un autre membre avant fusion dans `main`.
Les instructions d'installation et d'utilisation seront complétées au fil de l'intégration.

## Données, modèles et prétraitement (Arthur)

- `data/reference/` : le référentiel en CSV/JSON (8 blocs, 40 compétences, 12 métiers, outils, questionnaire), modifiable sans toucher au code. Détail dans `docs/DONNEES.md`, besoins de départ dans `docs/ANALYSE_EXIGENCES.md`.
- `src/skillmatch/schemas.py` : les objets partagés (référentiel, réponses d'un utilisateur, résultat d'analyse) ; `config.py` : chemins et paramètres de scoring.
- `src/skillmatch/data_loader.py` : lecture du référentiel et vérification de sa cohérence (un identifiant inconnu lève une `DataValidationError`).
- `src/skillmatch/preprocessing.py` : nettoyage, découpage en phrases (jamais plus de 40 mots, emojis seuls ignorés) et règles de polarité (négation, intention).
- Tests : `pytest tests/test_schemas.py tests/test_data_loader.py tests/test_preprocessing.py`.

## Encodeurs (Louis)

- `src/skillmatch/encoders.py` : les trois façons de transformer un texte en vecteur, derrière une même interface `TextEncoder` (vecteurs de norme 1, donc cosinus = produit scalaire).
  - **SBERT** (`paraphrase-multilingual-MiniLM-L12-v2`) : l'encodeur principal, qui tient compte du contexte et du sens.
  - **TF-IDF** : la référence « mots-clés », qui ne rapproche que des textes ayant des mots en commun.
  - **fastText** : moyenne de vecteurs de mots, qui comprend les synonymes mais pas le contexte ni la négation.
- `scripts/download_fasttext.py` : téléchargement des vecteurs fastText (~500 Mo, facultatif).
- Tests : `pytest tests/test_encoders.py tests/test_fasttext.py`. Les tests SBERT sont marqués `slow` (chargement du modèle) : `pytest -m "not slow"` pour les ignorer.
