# Résultats d'évaluation

*Fichier généré par `python scripts/evaluate.py` — ne pas éditer à la main.*

## 1. Protocole

- **Développement** : 12 profils de démonstration. Servent *uniquement* à calibrer (τ0, τ1) de chaque encodeur (règle des centiles, §2) et à caler les seuils d'adéquation.
- **Test** (jamais utilisé pour régler quoi que ce soit) : 24 profils inédits (moitié français, moitié anglais), 120 paraphrases (80 FR, 40 EN) et 20 phrases négatives.
- Métriques : **Top-1** (bon métier/compétence en tête), **Top-3**, **MRR** (moyenne de 1/rang), **Top-1 tolérant** (le premier métier est l'attendu ou un métier jugé défendable lors de l'annotation, ex. ML Engineer ↔ MLOps). Intervalles de confiance à 95 % par bootstrap (2 000 tirages).
- Modes d'ablation des réponses : *complet* (tout), *texte* (texte libre seul, sans Likert, outils ni questions guidées), *preuves* (descriptions d'expériences seules, sans aspirations).

## 2. Calibration du cosinus (jeu de développement)

τ0 = 75e centile de toutes les paires phrase × compétence (bruit de fond) ; τ1 = 75e centile du meilleur cosinus de chaque phrase (correspondance franche). Règle non supervisée : elle n'utilise aucune étiquette.

| Encodeur | τ0 | τ1 |
|---|---|---|
| TF-IDF (lexical) | 0.000 | 0.260 |
| fastText FR (vecteurs de mots) | 0.549 | 0.726 |
| Vecteurs de mots statiques multilingues | 0.151 | 0.420 |
| SBERT anglais MiniLM-L6 (sujet) | 0.317 | 0.557 |
| SBERT multilingue MiniLM (retenu) | 0.329 | 0.596 |
| E5 multilingue small | 0.843 | 0.879 |
| SBERT multilingue MPNet | 0.374 | 0.627 |

## 3. Recherche de compétence sur les paraphrases (test)

Chaque phrase décrit une compétence **sans reprendre le vocabulaire du référentiel** ; on classe les 40 compétences par similarité cosinus (hasard : Top-1 = 2,5 %, MRR ≈ 0,11). C'est le test le plus direct de la capacité *sémantique*.

| Encodeur | Famille | Top-1 | Top-3 | MRR [IC 95 %] | MRR FR | MRR EN |
|---|---|---|---|---|---|---|
| TF-IDF (lexical) | lexical : mots identiques | 13% | 20% | 0.22 [0.16–0.28] | 0.22 | 0.21 |
| fastText FR (vecteurs de mots) | embeddings de mots fastText français, moyenne pondérée par l'IDF, sans contexte | 12% | 23% | 0.24 [0.19–0.30] | 0.27 | 0.18 |
| Vecteurs de mots statiques multilingues | embeddings de mots entraînés pour la similarité, moyennés, sans contexte | 31% | 56% | 0.47 [0.40–0.54] | 0.41 | 0.58 |
| SBERT anglais MiniLM-L6 (sujet) | contextuel, entraîné sur l'anglais (pseudo-code du sujet) | 29% | 47% | 0.42 [0.36–0.50] | 0.34 | 0.58 |
| **SBERT multilingue MiniLM (retenu)** | contextuel multilingue, 12 couches, dim. 384 | 44% | 64% | 0.58 [0.51–0.65] | 0.55 | 0.64 |
| E5 multilingue small | contextuel multilingue (E5), dim. 384 | 25% | 48% | 0.40 [0.34–0.47] | 0.30 | 0.59 |
| SBERT multilingue MPNet | contextuel multilingue, 12 couches, dim. 768 | 47% | 69% | 0.61 [0.54–0.68] | 0.61 | 0.60 |

TF-IDF ne trouve **aucun mot commun** avec le référentiel pour 51 phrases sur 120.

## 4. Recommandation de métier sur les profils de test

| Encodeur | Mode | Top-1 | Top-1 tolérant | Top-3 | MRR |
|---|---|---|---|---|---|
| TF-IDF (lexical) | complet | 96% | 96% | 100% | 0.98 |
| TF-IDF (lexical) | texte | 92% | 92% | 100% | 0.96 [0.90–1.00] |
| TF-IDF (lexical) | preuves | 67% | 75% | 100% | 0.81 |
| fastText FR (vecteurs de mots) | complet | 92% | 92% | 100% | 0.96 |
| fastText FR (vecteurs de mots) | texte | 75% | 75% | 96% | 0.85 [0.74–0.94] |
| fastText FR (vecteurs de mots) | preuves | 62% | 62% | 88% | 0.77 |
| Vecteurs de mots statiques multilingues | complet | 96% | 96% | 100% | 0.98 |
| Vecteurs de mots statiques multilingues | texte | 92% | 92% | 100% | 0.95 [0.88–1.00] |
| Vecteurs de mots statiques multilingues | preuves | 79% | 79% | 92% | 0.87 |
| SBERT anglais MiniLM-L6 (sujet) | complet | 92% | 96% | 100% | 0.96 |
| SBERT anglais MiniLM-L6 (sujet) | texte | 88% | 92% | 100% | 0.93 [0.85–1.00] |
| SBERT anglais MiniLM-L6 (sujet) | preuves | 83% | 88% | 100% | 0.92 |
| **SBERT multilingue MiniLM (retenu)** | complet | 92% | 96% | 100% | 0.96 |
| **SBERT multilingue MiniLM (retenu)** | texte | 88% | 92% | 100% | 0.94 [0.88–1.00] |
| **SBERT multilingue MiniLM (retenu)** | preuves | 83% | 88% | 100% | 0.91 |
| E5 multilingue small | complet | 92% | 96% | 100% | 0.96 |
| E5 multilingue small | texte | 96% | 100% | 100% | 0.98 [0.94–1.00] |
| E5 multilingue small | preuves | 75% | 75% | 96% | 0.86 |
| SBERT multilingue MPNet | complet | 92% | 96% | 100% | 0.96 |
| SBERT multilingue MPNet | texte | 92% | 96% | 100% | 0.96 [0.90–1.00] |
| SBERT multilingue MPNet | preuves | 83% | 83% | 100% | 0.91 |

Temps d'analyse d'un profil (CPU, cache vidé) et taille du modèle :

| Encodeur | Taille | ms / profil |
|---|---|---|
| TF-IDF (lexical) | — | 1.5 |
| fastText FR (vecteurs de mots) | 360 Mo | 1.3 |
| Vecteurs de mots statiques multilingues | 435 Mo | 2.5 |
| SBERT anglais MiniLM-L6 (sujet) | 91 Mo | 48.2 |
| SBERT multilingue MiniLM (retenu) | 471 Mo | 93.8 |
| E5 multilingue small | 471 Mo | 104.7 |
| SBERT multilingue MPNet | 1,1 Go | 368.3 |

## 5. Ablations du pipeline (encodeur retenu, profils de test)

Chaque ligne retire **un seul** choix de conception ; le reste est identique.

| Variante | MRR complet | Top-1 complet | MRR texte seul | Top-1 texte seul |
|---|---|---|---|---|
| pipeline complet (retenu) | 0.96 | 92% | 0.94 | 88% |
| sans segmentation (1 vecteur par réponse) | 0.98 | 96% | 0.96 | 92% |
| agrégation moyenne au lieu du max | 0.96 | 92% | 0.90 | 79% |
| sans calibration (cosinus brut) | 1.00 | 100% | 0.98 | 96% |
| sans règles de polarité | 0.96 | 92% | 0.94 | 88% |

**Contrôle hors sujet** (3 profils parlant de cuisine, de football, de jardinage) : un score interprétable doit rester proche de 0.

| Variante | Hors sujet : couverture | Hors sujet : 1er métier | Test : score médian du bon métier | Test : bon métier en « adéquation forte » |
|---|---|---|---|---|
| avec calibration (retenu) | 0% | 0% | 65% | 88% |
| sans calibration | 5% | 7% | 56% | 17% |

**Lecture** : sans calibration, le classement des métiers est aussi bon, voire meilleur sur ce petit jeu (écart de 1 à 2 profils sur 24, dans l'intervalle de confiance), car les cosinus faibles restent informatifs pour départager deux métiers voisins. Mais les scores perdent leur sens absolu : l'échelle est écrasée (un texte hors sujet n'est plus à 0, le bon métier n'atteint presque jamais le seuil « adéquation forte ») et les statuts « acquise » / « partielle » deviennent arbitraires. La calibration est conservée pour l'**interprétabilité** ; le coût en classement est mesuré ici plutôt que caché. Même raisonnement pour la segmentation : elle permet de citer la phrase-preuve exacte dans l'explication, pour un écart de classement non significatif.

Texte encodé pour représenter une compétence :

| Texte de la compétence | MRR paraphrases | Top-1 paraphrases | MRR profils (texte) |
|---|---|---|---|
| nom | 0.42 | 27% | 0.95 |
| description | 0.60 | 47% | 0.94 |
| nom + description | 0.58 | 44% | 0.94 |
| nom + description + mots-clés | 0.59 | 44% | 0.96 |

## 6. Phrases négatives

Sur 20 phrases du type « Je n'ai jamais écrit de requête SQL », le cosinus moyen avec la compétence visée vaut **0.39** : sans traitement, **70%** d'entre elles créent une preuve de compétence (score sémantique moyen 0.37). Avec les règles de polarité, **0%**.

## 7. Sensibilité des poids (MRR, mode complet)

Le paramètre varie seul, les autres gardent leur valeur par défaut (α = 0,7 ; β = 0,8 ; poids cœur = 2).

**α (texte libre vs déclaratif)**

| valeur | 0.0 | 0.2 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| MRR dev | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| MRR test | 0.96 | 0.96 | 0.98 | 0.96 | 0.96 | 0.96 | 0.96 | 0.94 | 0.94 |
| Top-1 test | 92% | 92% | 96% | 92% | 92% | 92% | 92% | 88% | 88% |

**β (couverture vs aspirations)**

| valeur | 0.0 | 0.2 | 0.4 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| MRR dev | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| MRR test | 0.90 | 0.96 | 0.96 | 0.96 | 0.98 | 0.96 | 0.94 | 0.92 |
| Top-1 test | 79% | 92% | 92% | 92% | 96% | 92% | 88% | 83% |

**poids d'une compétence cœur**

| valeur | 1.0 | 1.5 | 2.0 | 3.0 | 4.0 |
|---|---|---|---|---|---|
| MRR dev | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| MRR test | 0.92 | 0.96 | 0.96 | 0.96 | 0.96 |
| Top-1 test | 83% | 92% | 92% | 92% | 92% |

## 8. Justification des seuils

**Compétences** (texte seul, S_c = α·s_c, paraphrases de test) : part des paires positives (la compétence décrite) et négatives (les 39 autres) qui dépassent chaque seuil.

| Seuil sur S_c | Positives au-dessus | Négatives au-dessus | Précision |
|---|---|---|---|
| 0.20 | 52% | 4.4% | 24% |
| 0.30 | 45% | 1.9% | 38% |
| 0.35 | 38% | 1.3% | 43% |
| 0.45 | 21% | 0.4% | 56% |
| 0.50 | 17% | 0.2% | 64% |
| 0.60 | 11% | 0.1% | 76% |

**Métiers** : distribution du score du métier attendu et des métiers non pertinents (classés 4e et au-delà).

| Jeu | attendu : min | attendu : médiane | non pertinents : médiane | non pertinents : P90 | non pertinents < 0,40 | attendu < 0,40 |
|---|---|---|---|---|---|---|
| dev | 0.50 | 0.69 | 0.20 | 0.36 | 94% | 0% |
| test | 0.55 | 0.65 | 0.18 | 0.35 | 96% | 0% |

## 9. Détail des profils de test (encodeur retenu, mode complet)

| Profil | Attendu | Rang | Top-1 tolérant | Top 3 proposé |
|---|---|---|---|---|
| Léa — reconversion marketing (FR) | J01 | 1 | oui | Data Analyst, Consultant BI / Analyste décisionnel, Data Engineer |
| Ben — e-commerce analyst (EN) | J01 | 1 | oui | Data Analyst, Consultant BI / Analyste décisionnel, Data Engineer |
| Pauline — consultante décisionnel (FR) | J02 | 1 | oui | Consultant BI / Analyste décisionnel, Data Analyst, Chef de projet Data / IA |
| Karim — développeur BI bancaire (FR) | J02 | 1 | oui | Consultant BI / Analyste décisionnel, Data Analyst, Data Engineer |
| Manon — data scientist assurance (FR) | J03 | 1 | oui | Data Scientist, Data Analyst, Machine Learning Engineer |
| Alex — predictive modelling (EN) | J03 | 1 | oui | Data Scientist, Machine Learning Engineer, Data Analyst |
| Romain — ingénieur ML (FR) | J04 | 1 | oui | Machine Learning Engineer, Ingénieur MLOps, Data Scientist |
| Sam — ML platform (EN) | J04 | 1 | oui | Machine Learning Engineer, Ingénieur MLOps, Data Scientist |
| Clara — textes juridiques (FR) | J05 | 1 | oui | Ingénieur NLP, Ingénieur IA générative / LLM, Chercheur en IA (Research Scientist) |
| Omar — sentiment analysis (EN) | J05 | 1 | oui | Ingénieur NLP, Ingénieur IA générative / LLM, Data Scientist |
| Inès — assistant documentaire (FR) | J06 | 2 | oui | Ingénieur NLP, Ingénieur IA générative / LLM, Chef de projet Data / IA |
| Tom — LLM agents (EN) | J06 | 1 | oui | Ingénieur IA générative / LLM, Chef de projet Data / IA, Machine Learning Engineer |
| Hugo — contrôle qualité visuel (FR) | J07 | 1 | oui | Ingénieur Computer Vision, Chercheur en IA (Research Scientist), Machine Learning Engineer |
| Lina — medical imaging (EN) | J07 | 1 | oui | Ingénieur Computer Vision, Data Scientist, Chercheur en IA (Research Scientist) |
| Nathan — plateforme de données (FR) | J08 | 1 | oui | Data Engineer, Data Analyst, Consultant BI / Analyste décisionnel |
| Eva — data pipelines (EN) | J08 | 1 | oui | Data Engineer, Consultant BI / Analyste décisionnel, Data Analyst |
| Julien — industrialisation des modèles (FR) | J09 | 1 | oui | Ingénieur MLOps, Machine Learning Engineer, Chef de projet Data / IA |
| Priya — MLOps (EN) | J09 | 1 | oui | Ingénieur MLOps, Machine Learning Engineer, Data Engineer |
| Claire — biostatisticienne (FR) | J10 | 1 | oui | Statisticien / Biostatisticien, Data Scientist, Data Analyst |
| Daniel — experimentation (EN) | J10 | 1 | oui | Statisticien / Biostatisticien, Data Analyst, Data Scientist |
| Léo — doctorant en apprentissage (FR) | J11 | 1 | oui | Chercheur en IA (Research Scientist), Ingénieur Computer Vision, Machine Learning Engineer |
| Mia — research scientist (EN) | J11 | 2 | non | Ingénieur Computer Vision, Chercheur en IA (Research Scientist), Machine Learning Engineer |
| Sophie — cheffe de projet data (FR) | J12 | 1 | oui | Chef de projet Data / IA, Consultant BI / Analyste décisionnel, Data Engineer |
| David — product owner data (EN) | J12 | 1 | oui | Chef de projet Data / IA, Consultant BI / Analyste décisionnel, Data Analyst |

Paraphrases les plus difficiles pour l'encodeur retenu :

| Phrase | Attendu | Prédit | Rang |
|---|---|---|---|
| J'ai créé un assistant qui consulte nos documents internes puis rédige une réponse en citant ses sources. | IA générative, LLM et RAG | Compréhension des besoins métier | 30 |
| I built an assistant that looks up relevant passages in internal documentation before writing its answer. | IA générative, LLM et RAG | Prétraitement du texte | 27 |
| J'ai appris à un algorithme à reconnaître les e-mails frauduleux à partir d'exemples étiquetés. | Apprentissage supervisé | Vision par ordinateur | 25 |
| J'ai construit un assistant qui va chercher les passages utiles dans la documentation interne avant de rédiger sa réponse. | IA générative, LLM et RAG | Prétraitement du texte | 23 |
| I taught an algorithm to flag fraudulent transactions from labelled examples. | Apprentissage supervisé | Prétraitement du texte | 22 |
| J'ai automatisé la récupération quotidienne des fichiers des partenaires, leur mise en forme et leur chargement dans notre base d'analyse. | Pipelines de données ETL/ELT | Conteneurisation et CI/CD | 19 |
