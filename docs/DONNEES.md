# Jeu de données de référence

## Origine

Le référentiel est **construit manuellement par l'équipe** pour le périmètre « métiers de la Data & de l'IA ». Il s'inspire de deux référentiels publics cités dans le sujet :

- le **ROME** de France Travail (fiches métiers, savoir-faire) ;
- le **cadre européen e-CF 3.0** (compétences numériques).

Ces référentiels sont trop généraux pour le périmètre data/IA : le ROME ne distingue pas un ingénieur NLP d'un ingénieur MLOps. Nous avons donc **reformulé** les compétences en phrases descriptives, adaptées à la comparaison sémantique. Aucun contenu n'est importé tel quel. Le format reste compatible avec un import futur du ROME ou de l'ESCO.

## Structure

| Fichier | Contenu | Clés |
|---|---|---|
| `data/reference/blocks.csv` | 8 blocs de compétences | `block_id`, `name`, `description`, `weight` (W_b) |
| `data/reference/competencies.csv` | 40 compétences (5 par bloc) | `competency_id`, `name`, `description`, `block_id`, `keywords` (séparés par `;`) |
| `data/reference/jobs.csv` | 12 métiers | `job_id`, `title`, `description`, `core_competencies`, `secondary_competencies` |
| `data/reference/tools.csv` | 27 outils (cases à cocher) | `tool`, `competency_ids` |
| `data/reference/questionnaire.json` | Questions et modalités | questions ouvertes (`purpose` : `skills` ou `interests`), questions guidées → compétences |
| `data/demo_profiles.json` | 12 profils de démonstration annotés (**jeu de développement**) | `label`, `expected_job`, `responses` |
| `data/eval/test_profiles.json` | 24 profils inédits, 2 par métier, 12 FR + 12 EN (**jeu de test**) | `profile_id`, `label`, `expected_job`, `acceptable_jobs`, `responses` |
| `data/eval/paraphrases.csv` | 120 paraphrases : 3 par compétence (2 FR, 1 EN) | `competency_id`, `lang`, `variant`, `sentence` |
| `data/eval/negations.csv` | 20 phrases négatives (15 FR, 5 EN) | `competency_id`, `lang`, `sentence` |

Relations :

```
Block 1 ── n Competency n ── n Job          (cœur : poids 2 ; complémentaire : poids 1)
                 ▲  ▲
     Tool n ─────┘  └───── n GuidedQuestion
```

Une même compétence peut appartenir à plusieurs métiers. Par exemple, *Requêtage SQL* intervient pour Data Analyst, Consultant BI et Data Engineer. Une preuve de compétence fait donc monter le score de tous ces métiers, comme dans l'exemple du sujet.

## Règles de rédaction

- **Description = phrase complète à l'infinitif**, d'au moins 5 mots, avec exemples d'outils. Elle donne au modèle le contexte qu'un simple mot-clé n'a pas. Le texte encodé est `nom + ". " + description`.
- Les **mots-clés** servent à l'affichage et documentent la compétence. Ils ne participent pas au score sémantique.
- Les métiers ont 3 à 5 compétences **cœur**, qui définissent le métier, et 2 à 5 compétences **complémentaires**.
- Les **paraphrases d'évaluation** évitent volontairement les mots du nom et de la description de la compétence visée.

## Jeux d'évaluation (développement / test)

- **Développement** (`demo_profiles.json`) : sert à la démonstration et *uniquement* à calibrer (τ0, τ1) et à caler les seuils.
- **Test** (`data/eval/`) : rédigé ensuite et **jamais utilisé pour régler** un poids ou un seuil. Les profils de test varient les styles : reconversion, vocabulaire non technique, réponses en anglais, profils à la frontière de deux métiers. Quand un second métier est défendable (ex. ML Engineer ↔ MLOps), il est noté dans `acceptable_jobs` et sert au « Top-1 tolérant » ; le métier attendu reste unique pour le Top-1 strict.
- Les phrases négatives (« Je n'ai jamais écrit de requête SQL ») mesurent les fausses preuves créées par une négation.
- Limite assumée : jeux construits par l'équipe, de petite taille. Ils comparent des approches et vérifient la cohérence ; ils ne remplacent pas de vraies réponses (que l'application collecte en JSON/CSV).

## Prétraitement

| Étape | Référentiel | Réponses utilisateur |
|---|---|---|
| Lecture | `pandas.read_csv(dtype=str)`, suppression des espaces | — |
| Validation | Unicité des IDs, références connues, blocs non vides, descriptions ≥ 5 mots | Seuil minimal de mots dans l'interface |
| Normalisation | — | Unicode NFC, apostrophes, puces, espaces |
| Segmentation | — (une description = une unité) | Phrases, puis propositions si > 40 mots ; fragments < 2 mots ignorés ; doublons retirés |
| Polarité | — | Négations écartées des preuves, intentions reversées dans les aspirations (règles `sentence_polarity`) |
| Encodage | SBERT, une fois au démarrage | SBERT, avec cache par phrase |

## Vecteurs de mots fastText (comparaison)

Pour comparer avec des embeddings de mots, on utilise les vecteurs **fastText français pré-entraînés** `cc.fr.300` (Facebook AI, Common Crawl + Wikipédia, licence CC BY-SA 3.0). `python scripts/download_fasttext.py` lit le début du fichier pendant le téléchargement et garde les **600 000 mots les plus fréquents**, stockés en float16 dans `data/models/` (~360 Mo, exclu de Git). Avec 200 000 mots, trop de termes techniques manquaient (PyTorch, NLP, MLOps…). Il reste une trentaine de mots inconnus dans nos données (Keras, LangChain, surapprentissage…), ignorés lors de la moyenne.

## Données collectées

Chaque soumission est enregistrée dans `data/responses/<horodatage>_<id>.json` (réponses, résultats, phrases écartées). `storage.export_csv()` produit `submissions.csv`, une ligne par soumission (réponses à plat, couverture par bloc, top 3), et l'onglet « Données » propose le téléchargement JSON ou CSV. Le pseudonyme est facultatif. Les fichiers restent locaux et sont exclus de Git (`.gitignore`).

## Étendre le référentiel

Ajouter une ligne dans le CSV concerné suffit, sans modifier le code. La validation au démarrage signale toute incohérence, par exemple un métier qui pointe vers une compétence inexistante.
