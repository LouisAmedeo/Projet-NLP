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

Support de la soutenance : [`docs/presentation/SkillMatch-Soutenance.pptx`](docs/presentation/SkillMatch-Soutenance.pptx) (14 diapos, notes du présentateur incluses).
Les instructions d'installation et d'utilisation seront complétées au fil de l'intégration.

## Données, modèles et prétraitement (Arthur)

- `data/reference/` : le référentiel en CSV/JSON (8 blocs, 40 compétences, 12 métiers, outils, questionnaire), modifiable sans toucher au code. Détail dans `docs/DONNEES.md`, besoins de départ dans `docs/ANALYSE_EXIGENCES.md`.
- `src/skillmatch/schemas.py` : les objets partagés (référentiel, réponses d'un utilisateur, résultat d'analyse) ; `config.py` : chemins et paramètres de scoring.
- `src/skillmatch/data_loader.py` : lecture du référentiel et vérification de sa cohérence (un identifiant inconnu lève une `DataValidationError`).
- `src/skillmatch/preprocessing.py` : nettoyage, découpage en phrases (jamais plus de 40 mots, emojis seuls ignorés) et règles de polarité (négation, intention).
- Tests : `pytest tests/test_schemas.py tests/test_data_loader.py tests/test_preprocessing.py`.
- `notebooks/SkillMatch_pipeline.ipynb` : le notebook qui déroule tout le pipeline pas à pas (référentiel, prétraitement, encodeurs, scoring, évaluation, bonus RAG/LLM), déjà exécuté. Il se régénère avec `python scripts/build_notebook.py` (`--no-exec` pour ne pas l'exécuter) ; sans serveur LLM, la partie bonus passe automatiquement en repli sans IA.

## Encodeurs (Louis)

- `src/skillmatch/encoders.py` : les trois façons de transformer un texte en vecteur, derrière une même interface `TextEncoder` (vecteurs de norme 1, donc cosinus = produit scalaire).
  - **SBERT** (`paraphrase-multilingual-MiniLM-L12-v2`) : l'encodeur principal, qui tient compte du contexte et du sens.
  - **TF-IDF** : la référence « mots-clés », qui ne rapproche que des textes ayant des mots en commun.
  - **fastText** : moyenne de vecteurs de mots, qui comprend les synonymes mais pas le contexte ni la négation.
- `scripts/download_fasttext.py` : téléchargement des vecteurs fastText (~500 Mo, facultatif).
- Tests : `pytest tests/test_encoders.py tests/test_fasttext.py`. Les tests SBERT sont marqués `slow` (chargement du modèle) : `pytest -m "not slow"` pour les ignorer.

## Scoring et pipeline (Othmane)


Cette partie constitue le moteur de matching de SkillMatch. Elle exploite les données prétraitées et les représentations vectorielles pour analyser la correspondance entre le profil d'un candidat et les métiers du référentiel.

### Scoring — `src/skillmatch/scoring.py`

Calcul des scores de correspondance entre les compétences exprimées par le candidat et celles attendues pour chaque métier.

Le scoring permet notamment :
- De mesurer la similarité entre les expériences du candidat et les compétences recherchées.
- D'évaluer la couverture des compétences.
- De comparer les différents métiers.
- De produire des scores exploitables par le moteur de recommandation.

### Pipeline de matching — `src/skillmatch/matcher.py`

Orchestration du processus complet de matching grâce à la classe `SkillMatcher`.

Elle coordonne les différentes étapes :
- Récupération et traitement du profil candidat.
- Encodage des textes.
- Calcul des correspondances.
- Classement des métiers les plus adaptés.
- Production des résultats d'analyse.

### Explications — `src/skillmatch/explanations.py`

Génération d'explications permettant de comprendre les résultats du matching.

L'objectif est de rendre les recommandations interprétables en mettant en évidence les correspondances entre les expériences du candidat et les compétences associées aux métiers recommandés.

### Visualisation — `src/skillmatch/visualization.py`

Représentation graphique des résultats afin de faciliter leur interprétation.

Les visualisations permettent notamment de mieux comprendre les scores et la couverture des compétences.

### Stockage — `src/skillmatch/storage.py`

Gestion de la sauvegarde et du chargement des données et des résultats du matching.

### Données et tests

- `data/demo_profiles.json` : profils de démonstration.
- `tests/test_scoring.py` : tests du calcul des scores.
- `tests/test_matcher.py` : tests du pipeline de matching.
- `tests/conftest.py` : configuration et fixtures partagées pour les tests.

Tests :
```bash
python -m pytest tests/test_scoring.py tests/test_matcher.py
```

## Évaluation (Louis)

- `src/skillmatch/evaluation.py` : métriques (Top-1, Top-3, MRR, Top-1 tolérant), intervalles de confiance par bootstrap, calibration de chaque encodeur, ablations, test des négations et sensibilité des poids.
- `scripts/evaluate.py` : lance toute l'évaluation et régénère `docs/EVALUATION.md` et `docs/evaluation_results.json`.
- `data/eval/` : le jeu de test, jamais utilisé pour régler le système (24 profils, 120 paraphrases sans le vocabulaire du référentiel, 20 phrases négatives).
- Résultat clé (`docs/EVALUATION.md`, §3) : sur les paraphrases, SBERT retrouve la bonne compétence avec un MRR de 0,58, contre 0,22 pour TF-IDF, qui ne trouve aucun mot commun pour 51 phrases sur 120.
- Tests : `pytest tests/test_evaluation.py`.
- Couverture des tests : `pytest --cov=skillmatch --cov-report=term-missing`.

## Bonus LLM/RAG (Antoine)

Le moteur NLP reste la seule source de vérité : le LLM ne calcule aucun score, il rédige une explication à partir des faits produits par le moteur, et tout texte est vérifié avant d'être affiché.

- `src/skillmatch/rag.py` : index du référentiel (blocs, compétences, métiers découpés en passages), recherche vectorielle avec FAISS, ou NumPy si FAISS est absent.
- `src/skillmatch/llm.py` :
  - **explication d'une recommandation** (bonus A) et **questions/réponses sur le référentiel** (bonus C) ;
  - **contrat de citation** : le LLM cite `[C11]`, `[J03]`, `[P2]`, et le code remplace ces marqueurs par les vrais noms, scores et citations ;
  - **vérification déterministe** : identifiants connus, aucun nombre inventé, métier nommé ;
  - **repli automatique** sur l'explication à base de règles si le LLM est absent ou si sa réponse est rejetée.
- **Fournisseur du LLM**, choisi par variables d'environnement :
  - **API DeepSeek** : copier `.env.example` en `.env` et y mettre `DEEPSEEK_API_KEY=…`. L'URL `https://api.deepseek.com` et le modèle `deepseek-chat` sont alors utilisés par défaut. `.env` est ignoré par Git, et la clé n'apparaît jamais dans les journaux ni dans l'interface.
  - **Serveur local** compatible OpenAI (Ollama, llama.cpp) : `SKILLMATCH_LLM_URL` et `SKILLMATCH_LLM_MODEL`.
  - **Sans LLM** : tout fonctionne avec les explications à base de règles.
- Confidentialité : avec l'API DeepSeek, le profil du candidat (phrases et scores) est envoyé à un service externe. Un serveur local évite cet envoi.
- `scripts/banc_llm.py` : banc d'essai sur les 12 profils de démonstration et 4 questions. Il régénère `docs/BONUS_LLM.md` (taux d'acceptation, textes produits).
- Tests (aucun appel réseau : faux LLM et faux serveur HTTP) :
```bash
python -m pytest tests/test_llm_rag.py tests/test_llm_client.py
```

## Application Streamlit (Antoine)

```bash
streamlit run app.py
```

- `app.py` : questionnaire en 5 étapes, puis page Résultats. Elle affiche le top 3 expliqué, des graphiques (radar, classement, carte de similarité, carte sémantique), la comparaison sémantique / lexicale et l'export des réponses.
- **Intégration du LLM/RAG** :
  - **explication par l'IA** : rédigée automatiquement pour le métier n°1, sur demande pour les deux suivants ;
  - **questions/réponses** sur les métiers et les compétences, avec des suggestions ;
  - **traçabilité** : chaque texte indique son origine (IA vérifiée, règles, référentiel), le modèle, la durée et les sources du référentiel ;
  - **contrôle de l'utilisateur** : un interrupteur dans la barre latérale désactive l'IA, et un avertissement s'affiche quand le LLM est une API distante (DeepSeek).
- **Sans LLM**, l'application fonctionne à l'identique : explications à base de règles, et questions/réponses à partir du référentiel.
- `.streamlit/config.toml` : thème et désactivation de la télémétrie.
- Tests (`streamlit.testing`, TF-IDF et faux LLM, sans réseau) :
```bash
python -m pytest tests/test_app.py
```

## Dépôt de CV (Louis)

- À l'étape 4 du questionnaire, on peut déposer son CV (PDF, PNG ou JPG). Son texte remplit la question « Texte de votre CV », qu'on peut relire et corriger, puis il passe dans le même pipeline que les autres réponses (découpage en phrases, négations, SBERT, scoring).
- `src/skillmatch/cv_reader.py` : un PDF exporté depuis Word ou Canva est lu directement avec `pypdf`. Si le PDF n'a presque pas de texte (scan) ou si c'est une photo, on passe par l'OCR avec Tesseract.
- L'OCR est facultatif : il faut installer le programme Tesseract (`brew install tesseract` sur macOS, et `brew install tesseract-lang` pour le français). Sans lui, les PDF « texte » marchent quand même, et l'appli affiche un message clair pour les scans.
- Tests : `pytest tests/test_cv_reader.py` (les tests OCR sont sautés si Tesseract n'est pas installé).
