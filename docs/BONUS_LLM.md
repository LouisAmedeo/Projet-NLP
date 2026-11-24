# Bonus IA générative — banc d'essai

*Généré par `python scripts/banc_llm.py` le 17/11/2026 — modèle : qwen2.5:3b (local, 127.0.0.1:8094).*

**Explications acceptées par le vérificateur : 11/12** (sinon repli automatique sur l'explication à base de règles).

| Profil | Métier expliqué | Texte du LLM accepté | Durée | Contrôles (tentatives rejetées) |
|---|---|---|---|---|
| Camille — analyste en retail | Data Analyst | oui | 23 s | — |
| Hugo — ingénieur flux de données | Data Engineer | non (repli) | 29 s | tentative 1 : nombre absent des faits : 5, 6; tentative 2 : nombre absent des faits : 5, 6 |
| Sarah — NLP sur avis clients | Ingénieur NLP | oui | 20 s | — |
| Yanis — vision industrielle | Ingénieur Computer Vision | oui | 20 s | — |
| Inès — industrialisation des modèles | Ingénieur MLOps | oui | 17 s | — |
| Thomas — modèles prédictifs | Data Scientist | oui | 16 s | — |
| Julie — coordination de projets data | Chef de projet Data / IA | oui | 20 s | — |
| Mehdi — études cliniques | Statisticien / Biostatisticien | oui | 18 s | — |
| Nadia — décisionnel | Consultant BI / Analyste décisionnel | oui | 18 s | — |
| Lucas — assistants conversationnels | Ingénieur IA générative / LLM | oui | 25 s | tentative 1 : le métier recommandé (Ingénieur IA générative / LLM) n'est pas nommé |
| Élise — recherche en apprentissage profond | Chercheur en IA (Research Scientist) | oui | 20 s | — |
| Rayan — ingénierie ML | Machine Learning Engineer | oui | 17 s | — |

## Questions sur le référentiel

| Question | Voie | Durée | Contrôles |
|---|---|---|---|
| Qu'est-ce qui distingue un Data Engineer d'un ingénieur MLOps ? | référentiel | 0 s | — |
| Comment mesurer la qualité d'un modèle de classification ? | llm | 13 s | — |
| Qu'est-ce que le RAG et à quoi ça sert ? | extractif | 14 s | tentative 1 : trop de contenu absent des sources (39% des mots pleins appuyés, 60% requis); tentative 2 : trop de contenu absent des sources (31% des mots pleins appuyés, 60% requis) |
| Quelle est la recette de la tarte tatin ? | refus | 0 s | — |

Voies : `référentiel` = routeur déterministe (aucun LLM), `llm` = RAG + LLM vérifié, `extractif` = passages bruts, `refus` = hors sujet détecté sans LLM.

## Textes produits

### Camille — analyste en retail → Data Analyst

Votre profil est parfaitement adapté au métier de Data Analyst, avec des compétences en requêtage SQL, visualisation et tableaux de bord, ainsi que la programmation Python. Vos phrases citables montrent une vraie pratique de ces compétences. Pour progresser, vous pouvez vous concentrer sur le nettoyage et la préparation des données, qui sont actuellement peu démontrées. Continuez à enrichir votre expérience avec des projets de nettoyage de données et des pipelines d'ingestion pour améliorer votre expertise.
### Hugo — ingénieur flux de données → Data Engineer

*Repli : explication à base de règles affichée.*
### Sarah — NLP sur avis clients → Ingénieur NLP

Votre profil est parfaitement adapté à l' **Ingénieur NLP** (76%) : votre expertise en **Prétraitement du texte** (95%), en **Représentations vectorielles de mots** (85%) et en analyse sémantique **Analyse sémantique et recherche d'information** (75%) est mise en valeur par vos phrases citables. Vous avez déjà développé des moteurs de recherche sémantique et expliquez vos résultats avec des exemples concrets. Pour progresser, envisagez de travailler sur des projets plus ambitieux ou d'élargir vers un autre métier du top 3, comme l'Ingénieur IA générative **Ingénieur IA générative / LLM** (55%) ou le **Data Scientist** (38%), pour enrichir votre bagage méthodologique.
### Yanis — vision industrielle → Ingénieur Computer Vision

Votre profil est parfaitement adapté à l' **Ingénieur Computer Vision** (61%) : votre phrase « J'ai entraîné sur carte graphique un réseau convolutif qui localise les piétons dans des vidéos, en partant d'un modèle déjà entraîné sur ImageNet que j'ai réadapté » illustre votre expertise en vision par ordinateur, et « PyTorch pour l'entraînement, OpenCV pour manipuler les images » confirme votre maîtrise des frameworks de deep learning. **Vision par ordinateur** (100%) et **Frameworks de deep learning** (82%) sont des compétences cœur acquises, avec des exemples pratiques. Pour progresser, vous devriez approfondir **Réseaux de neurones** (15%) : concevoir et entraîner des réseaux de neurones profonds. Vous pouvez également explorer **Transfer learning et fine-tuning** (55%) pour améliorer votre capacité à réutiliser des modèles pré-entraînés.
### Inès — industrialisation des modèles → Ingénieur MLOps

Votre profil est parfaitement adapté à l' **Ingénieur MLOps** (73%), car vous avez déjà une solide expérience en suivie et monitoring de modèles **Suivi et monitoring de modèles** (86%) et en **Déploiement de modèles en production** (78%), confirmée par vos phrases citables « J'ai mis à disposition les modèles des data scientists sous forme de services web, empaquetés dans des conteneurs et orchestrés sur un cluster ». Ces compétences sont des atouts majeurs. Pour progresser, envisagez de mettre en place des projets plus ambitieux pour consolider ces points forts, ou envisagez d'élargir vers un autre métier du top 3, comme le **Data Engineer** (55%) ou le **Machine Learning Engineer** (44%), pour diversifier votre expertise.
### Thomas — modèles prédictifs → Data Scientist

Votre profil est parfaitement adapté au métier de Data Scientist, avec des points forts en programmation Python, en évaluation de modèles et en statistiques. Vos phrases citables illustrent une vraie pratique de ces compétences. Pour progresser, envisagez de réaliser des projets plus ambitieux ou d'élargir vers un autre métier du top 3, comme le Machine Learning Engineer. Vous pouvez également approfondir votre connaissance en statistiques inférentielles ou en apprentissage automatique.
### Julie — coordination de projets data → Chef de projet Data / IA

Ce métier de **Chef de projet Data / IA** (67%) vous correspond parfaitement, vous avez déjà des compétences solides en **Travail en équipe et collaboration** (100%) et en **Compréhension des besoins métier** (68%), comme le montrent vos phrases « J'ai mené des ateliers avec les utilisateurs pour comprendre leurs attentes et rédiger les spécifications » et « j'aime faire monter en compétences les juniors de l'équipe ». Pour progresser, vous devriez consolider ces points forts sur des projets plus ambitieux ou envisager d'élargir vers un autre métier du top 3, comme **Consultant BI / Analyste décisionnel** (45%), où vous avez également des compétences acquises en **Gestion de projet agile** (56%). Vos aspirations sont très alignées avec ce métier, et vous avez déjà des outils pour y parvenir.
### Mehdi — études cliniques → Statisticien / Biostatisticien

Votre profil est parfaitement adapté au métier de Statisticien / Biostatisticien. Vos points forts en probabilités et modélisation statistique, ainsi que votre expertise en expérimentation et tests A/B, sont des atouts majeurs. Pour progresser, envisagez de travailler sur des projets plus complexes ou de vous spécialiser dans un domaine spécifique comme la santé ou le marketing. Vous pouvez également explorer des opportunités de mentorat ou de coaching pour approfondir vos compétences.
### Nadia — décisionnel → Consultant BI / Analyste décisionnel

Votre profil est parfaitement adapté au métier de **Consultant BI / Analyste décisionnel** (71%) : votre **Requêtage SQL** (89%) et votre modélisation de données **Modélisation et entrepôts de données** (72%) sont des acquis majeurs, et votre **Compréhension des besoins métier** (57%) est partiellement démontrée par vos phrases citables. Pour progresser, envisagez de travailler sur des projets plus ambitieux pour consolider ces points forts, ou explorez un autre métier du top 3 comme **Data Analyst** (58%) ou **Data Engineer** (58%), qui correspondent également à vos aspirations.
### Lucas — assistants conversationnels → Ingénieur IA générative / LLM

Le métier recommandé est Ingénieur IA générative / LLM. Votre expertise en IA générative, LLM et RAG est précieuse, et vous avez déjà travaillé sur la formulation des instructions pour minimiser les hallucinations. Pour progresser, vous pourriez vous concentrer sur l'analyse sémantique et la recherche d'information, comme le soulignent vos phrases citables « J'ai travaillé la formulation des instructions données au modèle pour limiter les hallucinations » et « LangChain, une base vectorielle, l'API d'OpenAI et des modèles open source servis derrière FastAPI ». Cela vous permettrait d'élargir votre expertise et de vous adapter à de nouveaux projets.
### Élise — recherche en apprentissage profond → Chercheur en IA (Research Scientist)

Votre profil est parfaitement adapté au métier de Chercheur en IA **Chercheur en IA (Research Scientist)** (62%). Vos points forts en **Algèbre linéaire et optimisation** (85%) et en **Frameworks de deep learning** (79%) sont clairement démontrés par vos phrases citables. Vous avez également une bonne compréhension des recherches en IA **Recherche et état de l'art en IA** (59%), comme le montrent vos publications. Pour progresser, vous pouvez vous concentrer sur la compréhension des **Réseaux de neurones** (21%), qui est une compétence peu démontrée. Continuez à lire des articles scientifiques, à reproduire des résultats et à expérimenter de nouvelles architectures.
### Rayan — ingénierie ML → Machine Learning Engineer

Votre profil est parfaitement adapté au métier de **Machine Learning Engineer** (76%). Vos compétences en **Pipelines ML avec scikit-learn** (96%) et en **Déploiement de modèles en production** (81%) sont des atouts majeurs, appuyées par vos phrases citables. Pour progresser, envisagez de mettre en place des projets plus ambitieux pour consolider ces points forts, ou explorez un peu plus le métier d' **Ingénieur MLOps** (63%) pour diversifier votre expertise.

## Réponses aux questions

**Qu'est-ce qui distingue un Data Engineer d'un ingénieur MLOps ?** — *référentiel*

**Data Engineer** — Construit et maintient l'infrastructure de données : pipelines d'ingestion, entrepôts et lacs de données, traitements distribués et qualité des flux.

**Ingénieur MLOps** — Automatise le cycle de vie des modèles : conteneurisation, intégration et déploiement continus, suivi des expériences et monitoring en production sur le cloud.

- Compétences cœur communes : aucune
- Propres à Data Engineer : Requêtage SQL, Pipelines de données ETL/ELT, Traitement distribué Big Data, Modélisation et entrepôts de données
- Propres à Ingénieur MLOps : Déploiement de modèles en production, Conteneurisation et CI/CD, Suivi et monitoring de modèles, Cloud computing
**Comment mesurer la qualité d'un modèle de classification ?** — *llm*

Vous pouvez mesurer la qualité d'un modèle de classification avec des métriques telles que la précision, le rappel, l'F1, l'AUC et la RMSE.
**Qu'est-ce que le RAG et à quoi ça sert ?** — *extractif*

Passages du référentiel les plus proches de votre question :

- **[C25] IA générative, LLM et RAG** — Compétence IA générative, LLM et RAG (bloc NLP & IA générative) : Concevoir des applications à base de grands modèles de langage : prompt engineering, génération augmentée par récupération (RAG), agents et chatbots. Mots-clés : LLM, RAG, prompt engineering, chatbot, agents, LangChain. Métiers concernés : Ingénieur NLP (complémentaire); Ingénieur IA générative / LLM (cœur).
- **[B07] MLOps, Cloud & Logiciel** — Bloc MLOps, Cloud & Logiciel : Industrialiser, déployer, surveiller les modèles et appliquer les bonnes pratiques logicielles. Compétences du bloc : Déploiement de modèles en production, Conteneurisation et CI/CD, Suivi et monitoring de modèles, Cloud computing, Génie logiciel et versionnement.
- **[J09] Ingénieur MLOps** — Métier Ingénieur MLOps : Automatise le cycle de vie des modèles : conteneurisation, intégration et déploiement continus, suivi des expériences et monitoring en production sur le cloud. Compétences cœur : Déploiement de modèles en production, Conteneurisation et CI/CD, Suivi et monitoring de modèles, Cloud computing. Compétences complémentaires : Pipelines ML avec scikit-learn, Pipelines de données ETL/ELT, Génie logiciel et versionnement.
- **[B08] Gestion de projet & communication** — Bloc Gestion de projet & communication : Piloter des projets data, comprendre le métier, communiquer et travailler en équipe. Compétences du bloc : Gestion de projet agile, Compréhension des besoins métier, Communication et data storytelling, Travail en équipe et collaboration, Éthique et IA responsable.
**Quelle est la recette de la tarte tatin ?** — *refus*

Je ne trouve pas d'information sur ce sujet dans le référentiel SkillMatch.
