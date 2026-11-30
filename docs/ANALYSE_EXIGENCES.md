# Analyse des exigences et conception — *SkillMatch*

> Projet ECE ING5 Data & IA — « Analyse sémantique et systèmes intelligents de recommandation contextuelle » (Sarah Malaeb).
> Groupe : Louis Amedeo, Antoine Ferrer, Othmane Aifoute, Arthur Benatar.
> Thème retenu : **application de référence — cartographie des compétences et recommandation de profils professionnels (métiers de la Data & de l'IA)**.

---

## 1. Lecture critique du sujet

Le sujet évalue explicitement **trois choses** (cf. *Critères d'évaluation*) :

1. une **solution fonctionnelle** (questionnaire web + analyse sémantique + scoring + recommandations) ;
2. des **livrables** documentés : code commenté à chaque étape, notebooks, justification des choix ;
3. une **démonstration** qui met en avant **la partie sémantique, pas seulement le scoring numérique**, et les **difficultés rencontrées**.

Le point le plus discriminant est répété quatre fois dans le sujet (p. 3, 4, 16, 20) :
**l'analyse doit être sémantique et contextuelle, pas une correspondance de mots-clés ni un simple calcul sur des notes**.
Notre conception en tire quatre conséquences :

| Conséquence | Mise en œuvre |
|---|---|
| Le texte libre doit être le **signal principal** | Poids α = 0,7 sur la similarité sémantique ; Likert, outils et questions guidées ne sont qu'un signal d'appoint (0,3). |
| Il faut **prouver** que l'approche est sémantique | Jeu de 120 paraphrases **sans vocabulaire commun** avec le référentiel ; baseline TF-IDF et vecteurs de mots statiques branchés sur le même moteur (§7). |
| Les résultats doivent être **explicables** | Chaque compétence garde la **phrase de l'utilisateur** qui la justifie, réutilisée dans les explications, le panneau « Ce que le modèle a compris » et la carte de similarité. |
| Les **limites** d'un embedding doivent être traitées | Négations et intentions détectées par des règles transparentes ; cosinus calibré ; jeu de test séparé (§5, §7). |

---

## 2. Grille de conformité (exigences du sujet → preuve)

Légende : **O** = obligatoire, **R** = recommandé, **B** = bonus.

| ID | Exigence (source) | Type | Implémentation | Où le vérifier |
|---|---|---|---|---|
| E1.1 | Questionnaire web interactif, navigation entre types de questions | O | Assistant Streamlit en 5 étapes, barre de progression, retour arrière | `app.py`, démo |
| E1.2 | Questions ouvertes en quantité suffisante | O | 4 questions ouvertes « compétences » + 1 « aspirations » ; seuil de 15 mots, avertissement sous 60 | `questionnaire.json`, `render_open` |
| E1.3 | Échelles de Likert | O | Auto-évaluation 1–5 sur chacun des 8 blocs | étape 2 |
| E1.4 | Questions guidées | O | 8 questions oui/non (ex. « Avez-vous déjà utilisé des techniques de tokenisation ? »), reliées à des compétences | étape 3 |
| E1.5 | Choix simples / multiples, cases à cocher | O | Études, expérience (choix simple) ; domaines d'intérêt (multiple) ; 27 outils (cases) | étapes 1 et 3 |
| E1.6 | Stockage structuré (CSV/JSON/BD) | O | Un JSON horodaté par soumission + export CSV (une ligne par soumission) | `storage.py`, onglet « Données » |
| E2.1 | Catégories / blocs thématiques | O | 8 blocs, poids `W_b` | `blocks.csv` |
| E2.2 | Attributs, descriptions en langage naturel, mots-clés | O | 40 compétences : nom, description en phrase, mots-clés | `competencies.csv` |
| E2.3 | Relations catégories ↔ éléments recommandés | O | 12 métiers (compétences *cœur* / *complémentaires*), outil → compétences | `jobs.csv`, `tools.csv` |
| E2.4 | Documenter origine, structure, prétraitement | O | Origine (ROME, e-CF), règles de rédaction, validation | `docs/DONNEES.md`, notebook §2 |
| E3.1 | Prétraitement / normalisation | O | NFC, puces, espaces, segmentation en phrases et propositions, **règles de polarité** | `preprocessing.py` |
| E3.2 | Embeddings de mots (Word2Vec/GloVe/fastText) | O* | **Implémenté et comparé** : `FastTextEncoder` (vecteurs fastText français `cc.fr.300`, moyenne pondérée par l'IDF) et vecteurs de mots statiques multilingues, branchés sur le même moteur | `encoders.py`, `scripts/evaluate.py`, notebook §4 et §9 |
| E3.3 | Embeddings contextuels (BERT/SBERT) | O | `paraphrase-multilingual-MiniLM-L12-v2` | `encoders.py` |
| E3.4 | Similarité cosinus | O | Vecteurs L2-normalisés → produit scalaire = cosinus | `cosine_matrix` |
| E3.5 | Justifier modèle et similarité | O | §4 + comparaison chiffrée de 7 représentations | §4, `EVALUATION.md` |
| E4.1 | Score sémantique défini et **justifié** | O | Formules (1) à (6), sensibilité de chaque poids mesurée | §5, `scoring.py`, `EVALUATION.md` §7 |
| E4.2 | Score de **couverture** agrégeant les blocs | O | Couverture par bloc + couverture globale `Σ W·S / Σ W` (formule du sujet) | `matcher.py`, radar |
| E4.3 | Poids, seuils, contraintes | O | `ScoringConfig` figée et validée ; seuils justifiés par distributions | `config.py`, `EVALUATION.md` §8 |
| E5.1 | Liste classée, top 3 | O | Score par métier, classement complet, top 3 mis en avant | cartes de résultats |
| E5.2 | Score + critères + explication **à base de règles** | O | Forces (avec phrase-preuve et cosinus), lacunes, décomposition du score, affinité | `explanations.py` |
| E6.1 | Synthèse du profil | O | Résumé par règles (blocs dominants, couverture, phrases écartées) | encadré bleu |
| E6.2 | Visualisations (radar, barres, cartes de similarité) | O | Radar des blocs, classement des métiers, détail par métier, **carte de similarité compétences × phrases**, carte du sens (projection radiale des similarités) | `visualization.py` |
| E6.3 | Montrer comment les résultats découlent de l'analyse sémantique | O | Panneau « Ce que le modèle a compris », onglets Similarité / Carte du sens / vs TF-IDF / Compétences | page Résultats |
| L1 | Code commenté à chaque étape | O | Docstrings + commentaires d'étape dans tous les modules et scripts | `src/skillmatch/*` |
| L2 | Documentation intégrée au notebook | O | `notebooks/SkillMatch_pipeline.ipynb`, exécuté, figures statiques | notebook |
| L3 | Documentation PDF | R | Générée à partir de cette documentation (dépôt hors repo, cf. README) | PDF |
| L4 | Système fonctionnel **sans** IA générative | O | Aucun LLM requis ; bonus désactivé proprement s'il n'y a pas de serveur local | démo hors ligne |
| B-A | LLM pour expliquer les recommandations | B | LLM **local** (Ollama/llama.cpp), contrat de citation, vérification, repli | `llm.py`, `docs/BONUS_LLM.md` |
| B-C | RAG sur le référentiel | B | Passages citables indexés dans **FAISS** avec le même SBERT ; questions libres | `rag.py`, onglet « Interroger le référentiel » |
| P1 | Présentation : partie sémantique mise en avant, difficultés | O | Support de présentation + §9 de ce document | diapositives |

\* Le sujet cite Word2Vec/GloVe/fastText **comme exemples**. Nous les avons mesurés plutôt que seulement discutés.

---

## 3. Architecture

```
            ┌──────────────────────── app.py (Streamlit) ─────────────────────────┐
            │  Accueil → Profil → Auto-évaluation → Guidées/outils → Texte libre  │
            │        → Résultats (top 3, preuves, graphes, bonus IA facultatif)   │
            └───────────────┬───────────────────────────────────────▲─────────────┘
                            │ UserResponses                         │ AnalysisResult
                            ▼                                       │
  data/reference/*  ─► data_loader ─► ReferenceData ─► SkillMatcher.analyze()
  (CSV + JSON,            (validation                     │  1. preprocessing  (phrases + polarité)
   validés)                d'intégrité)                   │  2. encoder (SBERT | fastText | TF-IDF)
                                                          │  3. scoring        (formules 1–6)
                                                          │  4. explanations   (règles/templates)
                                                          ▼
                              storage (JSON/CSV)   visualization (Plotly)   rag + llm (bonus)
```

Principes appliqués :

- **Séparation des responsabilités** : le moteur (`src/skillmatch`) ne dépend pas de Streamlit ; il est utilisé tel quel par le notebook, les scripts et les tests.
- **Injection de dépendance de l'encodeur** (`TextEncoder` *Protocol*) : SBERT en production ; fastText, vecteurs statiques et TF-IDF comme points de comparaison ; TF-IDF aussi pour des tests rapides sans téléchargement.
- **Données pilotées par fichiers** : on étend le référentiel sans modifier le code ; la validation au chargement signale toute incohérence.
- **Fonctions de scoring pures** (`scoring.py`) et **configuration immuable** (`ScoringConfig`) : chaque poids et seuil est nommé, documenté, validé, et testé.
- **Le LLM n'est jamais une source de vérité** : il rédige à partir de faits fournis par le moteur ; son texte est vérifié avant affichage.

---

## 4. Choix NLP justifiés

### 4.1 Modèle d'embeddings : `paraphrase-multilingual-MiniLM-L12-v2` (SBERT)

| Critère | Vecteurs de mots (Word2Vec / GloVe / fastText) | BERT brut | **SBERT multilingue** |
|---|---|---|---|
| Représentation de **phrase** | moyenne des vecteurs de mots → ordre et contexte perdus | [CLS]/moyenne non entraînés pour la similarité | **entraîné** (réseau siamois) pour que cos ≈ similarité de sens |
| Contexte (« modèle » ML vs « modèle » de contrat) | non (1 vecteur par mot) | oui | oui |
| Français + anglais (réponses mixtes) | un modèle par langue en général | selon le modèle | **50+ langues dans un même espace** |
| Coût | très faible | élevé | **faible** (118 M paramètres, ≈ 0,1 s / profil sur CPU) |

**Mesures** (120 paraphrases de test, MRR) : TF-IDF 0,22 · **fastText français** (vecteurs `cc.fr.300` moyennés, pondérés par l'IDF) 0,24 · vecteurs de mots statiques multilingues 0,47 · MiniLM anglais du pseudo-code du sujet 0,42 (0,34 sur les phrases françaises) · **MiniLM multilingue 0,58** · E5 multilingue small 0,40 · MPNet multilingue 0,61.

- La **moyenne de vecteurs de mots** (fastText) ne fait pas mieux que TF-IDF sur les paraphrases et recule sur les profils en texte seul (Top-1 75 % contre 88 % pour SBERT) : en moyennant tous les mots, elle perd les mots-clés précis sans gagner le contexte. Cela justifie un modèle **contextuel de phrases**.
- MPNet n'est pas significativement meilleur que MiniLM (intervalles de confiance qui se chevauchent) pour un modèle 2,3× plus lourd et 3 à 4× plus lent : MiniLM multilingue est le meilleur compromis.

### 4.2 Similarité cosinus

Les embeddings sont normalisés (norme L2 = 1), donc `cos(u, v) = u · v`. Le cosinus est insensible à la longueur des textes (une réponse longue n'est pas favorisée mécaniquement) et c'est la mesure pour laquelle SBERT a été entraîné.

### 4.3 Prétraitement : minimal pour SBERT, mais deux étapes décisives

- **Fait** : normalisation Unicode (NFC), puces, espaces ; **segmentation en phrases** puis en propositions coordonnées à sujet propre (« …, et j'utilise… ») ; découpage des phrases > 40 mots.
- **Pas fait** (volontairement) : lemmatisation, mots vides, minuscules. Un Transformer exploite la syntaxe et les mots outils ; les retirer dégrade la représentation.
- **Pourquoi segmenter ?** L'embedding d'un paragraphe « moyenne » ses idées : une réponse qui parle de SQL *et* de Docker est proche d'aucun des deux. Chaque phrase devient une **unité de preuve** citable.
- **Règles de polarité** (`sentence_polarity`) : un embedding capte le *thème* d'une phrase, pas sa *polarité*. « Je n'ai jamais écrit de requête SQL » reste à cos 0,45 de la compétence SQL ; sur 20 phrases négatives, 70 % créaient une preuve. Les **négations** sont écartées, les **intentions** (« j'aimerais apprendre Docker ») sont reversées dans les aspirations. Les phrases mixtes sont coupées aux connecteurs de contraste (« …, mais je n'ai jamais… ») ; les fausses négations (« pas mal de SQL », « je n'hésite pas », « ne … que ») sont gérées. Résultat : 0 % de fausses preuves. Les phrases écartées sont **affichées** à l'utilisateur.
- La baseline TF-IDF reçoit le prétraitement lexical classique (minuscules, accents, mots vides) pour une comparaison loyale.

---

## 5. Mécanisme de scoring (formules)

Notations : `U = {u₁…u_m}` phrases-preuves (affirmatives) issues des réponses ouvertes **de compétences** ; `C` compétences ; `e(·)` embedding normalisé.

**(1) Preuve sémantique brute** — meilleure phrase pour chaque compétence :

  `r_c = max_i cos(e(u_i), e(c))`  (et `argmax` = phrase-preuve conservée pour l'explication)

*Pourquoi `max` et pas la moyenne (pseudo-code du sujet) ?* Une compétence est démontrée si **au moins une** phrase l'atteste ; moyenner pénalise les profils polyvalents. Mesuré : en texte seul, la moyenne fait chuter le Top-1 de 88 % à 79 %.

**(2) Calibration** — le cosinus n'est pas une probabilité : deux phrases sans rapport ont un cosinus de 0,1–0,3 (bruit de fond). On ramène sur [0, 1] :

  `s_c = clip( (r_c − τ₀) / (τ₁ − τ₀), 0, 1 )`, τ₀ = 0,33, τ₁ = 0,60

τ₀ = 75ᵉ centile de toutes les paires phrase × compétence, τ₁ = 75ᵉ centile du meilleur cosinus de chaque phrase, mesurés sur le **jeu de développement** (règle non supervisée, sans étiquette). *Effet mesuré* : sans calibration, un texte hors sujet obtient une couverture non nulle et le bon métier n'atteint « adéquation forte » que dans 17 % des profils de test (88 % avec) : les seuils perdent leur sens.

**(3) Signal déclaratif** — Likert du bloc `L_b ∈ {1..5}` et indicateur explicite `x_c ∈ {0,1}` (outil coché ou « oui » à une question guidée reliée à `c`) :

  `d_c = λ · x_c + (1 − λ) · (L_b − 1)/4`, λ = 0,5

**(4) Score de compétence** — le sémantique domine :

  `S_c = α · s_c + (1 − α) · d_c`, α = 0,7

*Justification* : l'auto-évaluation est sujette aux biais, le texte libre apporte des **preuves contextualisées**. Mesuré : texte seul (α = 1) et déclaratif seul (α = 0) font moins bien que leur combinaison ; plateau de 0,2 à 0,8, α = 0,7 garde la priorité au texte.

**(5) Couverture par bloc et couverture globale** — formule du sujet, `W_b` = poids du bloc (1 par défaut) :

  `B_b = moyenne_{c ∈ b} S_c`   `Coverage = Σ W_b · B_b / Σ W_b`

**(6) Score métier** — couverture pondérée des compétences requises (cœur `w = 2`, complémentaire `w = 1`) et affinité d'intérêt :

  `Cov_j = Σ_{c ∈ R_j} w_{jc} · S_c / Σ w_{jc}`
  `A_j = calib( cos(e(aspirations + intentions + domaines d'intérêt), e(description_j)) )`
  `Score_j = β · Cov_j + (1 − β) · A_j`, β = 0,8  (sans aspiration : `Score_j = Cov_j`)

*Pourquoi séparer compétences et aspirations ?* « J'aimerais faire du NLP » n'est pas une **preuve** de compétence. *Pourquoi un score par métier plutôt que des seuils sur un score global (exemple du sujet) ?* Avec des seuils globaux, un expert NLP sans compétences BI serait « Entry-level Analyst » ; le score par métier mesure l'adéquation au profil requis et produit naturellement un **top 3**. Mesuré : poids cœur = 1 (aucune distinction) fait chuter le Top-1 de 92 % à 83 % ; β = 1 (sans aspirations) à 83 %, β = 0 (aspirations seules) à 79 %.

**(7) Niveaux et seuils**

| Seuil | Valeur | Justification mesurée |
|---|---|---|
| Compétence acquise | `S_c ≥ 0,60` | en texte seul, précision 76 % sur les paraphrases : un statut « acquise » exige une preuve nette |
| Compétence partielle | `0,35 ≤ S_c < 0,60` | 38 % des paires positives au-dessus, 1,3 % des négatives |
| Adéquation forte | `Score_j ≥ 0,60` | médiane du métier attendu : 0,69 (dev), 0,65 (test) |
| Adéquation partielle | `0,40 ≤ Score_j < 0,60` | ≥ 94 % des métiers non pertinents en dessous, 100 % des métiers attendus au-dessus (dev **et** test) |

---

## 6. Explicabilité (sans IA générative)

Pour chaque métier du top 3, `explanations.py` produit par règles :

- **Forces** : les compétences requises de plus forte contribution `w_{jc} · S_c`, avec la **citation** de la phrase de l'utilisateur et son cosinus ;
- **Axes de progression** : compétences *cœur* avec `S_c < 0,35` ;
- **Affinité** : alignement des aspirations avec la description du poste ;
- **Décomposition chiffrée** : `Score = 0,8 × couverture + 0,2 × affinité`.

Le panneau « Ce que le modèle a compris » montre, phrase par phrase, la compétence la plus proche et son cosinus ; la carte de similarité montre toute la matrice.

---

## 7. Évaluation (détail : `docs/EVALUATION.md`, script `scripts/evaluate.py`)

Le sujet ne fournit pas de vérité terrain : nous avons construit un protocole **développement / test** séparé.

- **Développement** — 12 profils de démonstration : servent *uniquement* à calibrer (τ₀, τ₁) et à caler les seuils.
- **Test** — jamais utilisé pour régler quoi que ce soit : 24 profils inédits (12 FR, 12 EN, métiers défendables annotés), 120 paraphrases (80 FR, 40 EN) sans vocabulaire commun avec le référentiel, 20 phrases négatives.
- **Métriques** : Top-1, Top-1 tolérant, Top-3, MRR ; intervalles de confiance à 95 % par bootstrap.

Résultats clés (encodeur retenu) :

| Mesure | Valeur |
|---|---|
| Paraphrases — MRR (TF-IDF → SBERT) | 0,22 → **0,58** [0,51–0,65] |
| Paraphrases sans aucun mot commun pour TF-IDF | 51 / 120 |
| Profils de test — Top-1 / Top-1 tolérant / Top-3 (complet) | 92 % / 96 % / 100 % |
| Profils de test — Top-1 en **texte libre seul** | 88 % (Top-3 100 %) |
| Phrases négatives créant une fausse preuve (sans → avec règles) | 70 % → **0 %** |

Lecture honnête : sur les profils complets, toutes les représentations atteignent ≥ 92 % (les noms d'outils sont des indices lexicaux forts) ; l'avantage de SBERT porte sur les **formulations libres**, cas d'usage d'un questionnaire en langage naturel. Les ablations montrent que retirer la calibration ou la segmentation améliore légèrement le classement sur ce petit jeu (dans l'intervalle de confiance) : nous les gardons pour l'**interprétabilité** des scores et la **citation** des preuves, et le coût est mesuré plutôt que caché.

---

## 8. Bonus IA générative (facultatif, gratuit, local)

- **Bonus C — RAG** (`rag.py`) : le référentiel est découpé en 60 passages citables (`B05`, `C11`, `J03`) qui rappellent leurs relations, encodés avec le même SBERT et indexés dans **FAISS** (`IndexFlatIP` = cosinus exact ; repli NumPy). Questions libres : un **routeur déterministe** répond directement depuis le référentiel quand la question cite un métier (fiche ou comparaison) ; sinon passages → LLM vérifié ; sinon passages bruts ; hors sujet → refus écrit par le code.
- **Bonus A — explication par LLM local** (`llm.py`) : client compatible OpenAI (Ollama `qwen2.5:3b` par défaut, ou llama.cpp). Le LLM reçoit profil, scores qualitatifs, recommandation, critères et passages ; **il n'écrit aucun score** : il cite `[C11]`, `[J03]`, `[P2]` et le code insère les valeurs exactes du moteur.
- **Vérification avant affichage** (déterministe) : identifiants connus, aucun pourcentage ni nombre absent des faits, métier recommandé nommé, aucune compétence hors des faits, nom et identifiant concordants, cohérence force/lacune, ≥ 50 % des mots pleins appuyés par les faits (60 % pour une question). Échec → une relance avec la liste des erreurs → sinon **repli** sur l'explication à base de règles.
- **Mesuré** (`docs/BONUS_LLM.md`) : 11/12 explications acceptées avec Qwen2.5-3B sur CPU (≈ 20 s chacune) ; la 12ᵉ contenait des nombres inventés et a basculé sur l'explication à base de règles.
- L'application reste **100 % fonctionnelle sans LLM** : le bonus détecte l'absence de serveur et l'indique.

---

## 9. Difficultés rencontrées et solutions

| Difficulté | Constat (mesuré) | Solution |
|---|---|---|
| Un paragraphe « moyenne » ses idées | une réponse SQL + Docker n'était proche d'aucune des deux | segmentation en phrases et propositions |
| Cosinus jamais nul entre textes sans rapport | bruit de fond ≈ 0,2–0,33 | calibration (τ₀, τ₁) mesurée sur le jeu de développement |
| Négations prises pour des preuves | 70 % des phrases négatives créaient une preuve (cos moyen 0,39) | règles de polarité transparentes → 0 % |
| Aspirations confondues avec des compétences | « j'aimerais faire du NLP » gonflait le score NLP | question d'aspirations séparée + intentions reversées dans l'affinité |
| Réponses en français, en anglais ou mélangées | MiniLM anglais du sujet : MRR 0,34 sur le français | SBERT **multilingue** : 0,55 |
| Les vecteurs de mots suffisent-ils ? | fastText français moyenné : MRR 0,24 (≈ TF-IDF), Top-1 75 % en texte seul | modèle contextuel de phrases (SBERT) ; fastText gardé comme point de comparaison |
| Seuils globaux de l'exemple du sujet | un expert NLP serait « Entry-level Analyst » | score par métier (couverture pondérée cœur/complémentaire) → top 3 |
| Prouver que l'analyse est sémantique | les profils contiennent des noms d'outils, que TF-IDF repère aussi | 120 paraphrases sans vocabulaire commun ; 7 représentations comparées |
| Évaluer sans sur-apprendre | les réglages avaient été faits sur les profils de démo | jeu de **test séparé**, jamais utilisé pour régler ; intervalles de confiance |
| Un petit LLM invente ou se contredit | 1,5B : listes numérotées, une force décrite comme lacune, compétences d'un métier mélangées | contrat de citation, règles de cohérence, routeur déterministe, faits sans distracteurs, modèle 3B, repli |
| Lisibilité sur téléphone | radar tronqué, carte de similarité illisible, titres masqués | libellés coupés, carte transposée, panneau phrase → compétence, barre d'outils masquée |

---

## 10. Risques et parades

| Risque | Parade |
|---|---|
| Réponses trop courtes → peu de preuve | Compteur de mots, avertissement sous le seuil, signal déclaratif en appoint |
| Cosinus « bruit de fond » élevé | Calibration (2) fondée sur des mesures |
| Biais d'auto-évaluation | α = 0,7 : le texte domine |
| Négation, ironie, tournures rares | Règles de polarité (cas courants FR/EN) ; limite documentée (piste : modèle NLI) |
| Temps de chargement du modèle | `st.cache_resource`, embeddings du référentiel pré-calculés au démarrage, cache par phrase |
| Données personnelles | Pseudonyme facultatif, stockage local, `data/responses/` exclu de Git ; aucun appel réseau sans LLM local |
| Hallucination du LLM (bonus) | Le LLM ne fournit aucun score ; vérification déterministe ; repli automatique |
| Référentiel subjectif | Inspiré du ROME et de l'e-CF, documenté, modifiable sans code |
