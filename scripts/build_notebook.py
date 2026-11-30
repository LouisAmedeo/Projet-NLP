"""Génère (et exécute) le notebook de documentation du pipeline.

Usage :
    python scripts/build_notebook.py            # génère + exécute
    python scripts/build_notebook.py --no-exec  # génère seulement

Le notebook est généré par script pour rester synchronisé avec le code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "SkillMatch_pipeline.ipynb"

md, code = new_markdown_cell, new_code_cell

CELLS = [
    md("""# SkillMatch — Analyse sémantique et recommandation de métiers

**Projet ECE ING5 Data & IA — NLP** (Louis Amedeo, Antoine Ferrer, Othmane Aifoute, Arthur Benatar).

Ce notebook documente pas à pas le moteur utilisé par l'application web (`app.py`). Tout le code vient du
paquet `src/skillmatch` : le notebook et l'application exécutent **exactement** le même pipeline.

| § | Contenu | Exigence du sujet |
|---|---|---|
| 1 | Questionnaire et stockage des réponses | Exigence 1 |
| 2 | Jeu de données de référence | Exigence 2 |
| 3 | Prétraitement, segmentation et règles de polarité | Exigence 3 |
| 4 | Embeddings : pourquoi SBERT multilingue ? | Exigence 3 |
| 5 | Calibration du cosinus | Exigence 4 |
| 6 | Scoring pas à pas sur un profil | Exigence 4 |
| 7 | Recommandations et explications à base de règles | Exigence 5 |
| 8 | Visualisations | Exigence 6 |
| 9 | Évaluation sur un jeu de test annoté | justification des choix |
| 10 | Bonus : RAG et LLM local vérifié | bonus A et C |
| 11 | Difficultés rencontrées et solutions | présentation |
| 12 | Limites et perspectives | |

*Exécution* : `python scripts/build_notebook.py` régénère et exécute ce notebook (≈ 1 min sur CPU). Les chiffres
de la section 9 qui demandent d'autres modèles (≈ 2,5 Go) sont relus dans `docs/evaluation_results.json`,
produit par `python scripts/evaluate.py`."""),
    code("""# --- Imports et configuration -------------------------------------------------
import json
import logging
import os
import sys
import warnings
from pathlib import Path

os.environ.update(TQDM_DISABLE="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1", TRANSFORMERS_VERBOSITY="error")
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from IPython.display import Markdown, display

# Figures en PNG statiques : visibles partout (GitHub, Boostcamp, PDF) sans JavaScript.
# Il faut kaleido + un navigateur Chrome/Chromium ; sinon, repli sur les figures interactives.
# Les versions interactives sont de toute façon dans l'application Streamlit.
try:
    pio.to_image(go.Figure(), format="png", width=10, height=10)
    pio.renderers.default = "png"
    pio.renderers["png"].width, pio.renderers["png"].height, pio.renderers["png"].scale = 900, 480, 1.3
except Exception:
    pio.renderers.default = "notebook_connected"
pd.set_option("display.max_colwidth", 100)

from skillmatch import (ScoringConfig, SentenceTransformerEncoder, SkillMatcher, build_fasttext_encoder,
                        build_tfidf_encoder, load_demo_profiles, load_reference, load_test_profiles)
from skillmatch.config import FASTTEXT_VECTORS_PATH
from skillmatch import visualization as viz
from skillmatch.encoders import cosine_matrix

EVAL = json.loads((ROOT / "docs" / "evaluation_results.json").read_text(encoding="utf-8"))"""),

    md("""## 1. Questionnaire et stockage des réponses

Le questionnaire (`app.py`, 5 étapes) combine **les cinq types de questions** demandés :

| Type | Dans SkillMatch | Rôle dans le score |
|---|---|---|
| Choix simple | niveau d'études, expérience (liste, boutons radio) | synthèse du profil |
| Choix multiple | domaines d'intérêt | affinité d'intérêt (aspirations) |
| Échelle de Likert 1–5 | auto-évaluation sur chacun des 8 blocs | signal déclaratif `d_c` |
| Questions guidées oui/non | 8 questions, ex. « Avez-vous déjà utilisé des techniques de tokenisation ? » | indice explicite `x_c` |
| Cases à cocher | 27 outils (Python, SQL, Docker…) | indice explicite `x_c` |
| **Questions ouvertes** | 4 questions sur les compétences + 1 sur les aspirations | **preuves sémantiques** (signal principal) |

Les réponses sont structurées dans la dataclass `UserResponses`, puis **stockées en JSON** (une soumission par
fichier dans `data/responses/`, exclu de Git) et exportables en **CSV** (une ligne par soumission)."""),
    code("""ref = load_reference()
dev_profiles = load_demo_profiles()          # 12 profils de démonstration (jeu de développement)
test_profiles = load_test_profiles()         # 24 profils inédits (jeu de test)
q = ref.questionnaire
pd.DataFrame([{"question": o.question_id, "type": "ouverte (" + o.purpose + ")", "texte": o.text}
              for o in q.open_questions]
             + [{"question": g.question_id, "type": "guidée oui/non", "texte": g.text} for g in q.guided_questions])"""),
    code("""# Une soumission telle qu'elle est stockée (extrait), puis sa version CSV à plat
from skillmatch.storage import build_record, flatten_record
tfidf = build_tfidf_encoder(ref)
demo = dev_profiles[0]["responses"]
record = build_record(demo, SkillMatcher(ref, tfidf).analyze(demo))
print(json.dumps(record["responses"], ensure_ascii=False, indent=1)[:700], "…")
pd.Series(flatten_record(record)).head(12)"""),

    md("""## 2. Jeu de données de référence

Le référentiel (`data/reference/`) est **construit par l'équipe** en s'inspirant du ROME (France Travail) et du
cadre européen e-CF 3.0, reformulé en phrases descriptives adaptées à la comparaison sémantique
(origine et règles de rédaction : `docs/DONNEES.md`). Stocké en CSV/JSON, il s'étend sans toucher au code :

* `blocks.csv` — 8 blocs de compétences (catégories thématiques, poids `W_b`) ;
* `competencies.csv` — 40 compétences : **nom + description en langage naturel** + mots-clés ;
* `jobs.csv` — 12 métiers reliés à des compétences *cœur* (poids 2) et *complémentaires* (poids 1) ;
* `tools.csv` — outils proposés en cases à cocher, reliés aux compétences ;
* `questionnaire.json` — questions ouvertes, guidées, choix.

Au chargement, `load_reference()` **valide l'intégrité** (identifiants inconnus, blocs vides, doublons…)."""),
    code("""pd.DataFrame([{"bloc": b.block_id, "nom": b.name, "nb compétences": len(ref.competencies_of_block(b.block_id)),
               "description": b.description} for b in ref.blocks])"""),
    code("""pd.DataFrame([{"id": c.competency_id, "bloc": c.block_id, "compétence": c.name, "description": c.description,
               "mots-clés": ", ".join(c.keywords)} for c in ref.competencies]).head(8)"""),
    code("""pd.DataFrame([{"métier": j.title, "cœur": ", ".join(j.core_competencies),
               "complémentaires": ", ".join(j.secondary_competencies)} for j in ref.jobs])"""),
    md("""Comme dans l'exemple du sujet, une même compétence sert plusieurs métiers : une preuve de compétence fait
monter le score de **tous** les métiers qui la requièrent."""),
    code("""usage = {c.competency_id: [j.title for j in ref.jobs if c.competency_id in j.required_competencies]
         for c in ref.competencies}
pd.Series({ref.competency(k).name: len(v) for k, v in usage.items()}, name="nb de métiers").sort_values(
    ascending=False).head(8)"""),

    md("""## 3. Prétraitement, segmentation et règles de polarité

Pour SBERT, le prétraitement est **volontairement minimal** (Unicode NFC, puces, espaces) : un Transformer
exploite la syntaxe et les mots outils, les retirer dégraderait la représentation. Deux étapes comptent :

1. **Segmentation en phrases** (et en propositions coordonnées à sujet propre) : l'embedding d'un paragraphe
   entier « moyenne » ses idées ; chaque phrase devient une *unité de preuve* qu'on peut citer.
2. **Règles de polarité** : un embedding capte le *thème* d'une phrase mais mal sa *polarité*. Les phrases
   négatives (« je n'ai jamais… ») sont écartées des preuves ; les intentions (« j'aimerais apprendre… ») sont
   reversées dans les aspirations. Règles par expressions régulières, transparentes et testées."""),
    code("""from skillmatch.preprocessing import lexical_tokens, sentence_polarity, split_on_contrast, split_sentences
texte = ("- En stage, j'ai automatisé le reporting des ventes avec Python. J'ai aussi conçu un tableau de bord "
         "Power BI, et j'ai présenté les résultats à la direction.\\n- J'utilise SQL tous les jours, mais je n'ai "
         "jamais fait de deep learning. J'aimerais apprendre Docker.")
rows = []
for phrase in split_sentences(texte):
    for unit in split_on_contrast(phrase):
        rows.append({"unité de preuve": unit, "polarité": sentence_polarity(unit)})
pd.DataFrame(rows)"""),
    code("""# Pourquoi ces règles ? Le cosinus SBERT d'une phrase NÉGATIVE avec la compétence visée reste élevé :
sbert = SentenceTransformerEncoder()
matcher = SkillMatcher(ref, sbert)
paires = [("C02", "J'écris des requêtes SQL pour extraire des données."),
          ("C02", "Je n'ai jamais écrit de requête SQL."),
          ("C17", "I train deep models with PyTorch on GPU."),
          ("C17", "I have never used PyTorch.")]
pd.DataFrame([{"phrase": s, "compétence": ref.competency(c).name,
               "cos": round(float(cosine_matrix(sbert.encode([s]), sbert.encode([ref.competency(c).text]))[0, 0]), 2)}
              for c, s in paires])"""),
    code("""neg = EVAL["negations"]
print(f"Sur {EVAL['n']['negations']} phrases négatives (data/eval/negations.csv) : "
      f"{neg['sans_regles']['preuves_creees']:.0%} créent une preuve sans règles, "
      f"{neg['avec_regles']['preuves_creees']:.0%} avec les règles.")
# Prétraitement de la baseline lexicale (TF-IDF) : minuscules, sans accents, sans mots vides
lexical_tokens("J'ai conçu un tableau de bord pour la direction")"""),

    md("""## 4. Embeddings : pourquoi SBERT multilingue ?

Modèle retenu : **`paraphrase-multilingual-MiniLM-L12-v2`** (Sentence-BERT, 118 M paramètres, dim. 384).

* **Embeddings de phrase** entraînés (réseau siamois) pour que le cosinus reflète la similarité de sens — ce que
  ne garantit ni la moyenne de vecteurs de mots (Word2Vec/GloVe/fastText : ordre et contexte perdus), ni BERT brut.
* **Contextuel** : un même mot reçoit un sens différent selon la phrase (démonstration ci-dessous).
* **Multilingue** : les candidats écrivent en français, en anglais, ou mélangent (*fine-tuning*, *dashboard*).
* **Léger** : ≈ 0,1 s par profil sur CPU.

Les vecteurs sont L2-normalisés : `cos(u, v) = u · v`. La section 9 compare ce choix à six alternatives."""),
    code("""competence = ref.competency("C18")  # Vision par ordinateur
phrases = ["Mon système repère les rayures sur les pièces à partir des photos de la chaîne de production.",
           "J'utilise des CNN pour la détection d'objets dans des images.",
           "J'ai préparé le budget annuel du service comptable."]
rows = []
for name, enc in [("SBERT", sbert), ("TF-IDF", tfidf)]:
    sims = cosine_matrix(enc.encode(phrases), enc.encode([competence.text]))[:, 0]
    rows.append(pd.Series(sims.round(3), index=["paraphrase", "mots-clés", "hors sujet"], name=name))
print("Compétence :", competence.text)
pd.DataFrame(rows)"""),
    md("""**Lecture** : TF-IDF donne 0 à la paraphrase (aucun mot commun) alors que SBERT la reconnaît : c'est la
différence entre analyse *lexicale* et analyse *sémantique* demandée par le sujet.

### Vecteurs de mots (fastText) : sémantique, mais sans contexte

Le sujet cite aussi les **embeddings de mots** (Word2Vec, GloVe, fastText). On les a testés avec les vecteurs
fastText français pré-entraînés (`cc.fr.300`, Common Crawl + Wikipédia, 600 000 mots gardés ; à télécharger avec
`python scripts/download_fasttext.py`). Vecteur de phrase = **moyenne des vecteurs des mots**, pondérée par l'IDF
(les mots rares comptent plus), sans les mots vides. On n'a pas entraîné notre propre Word2Vec : notre corpus fait
quelques milliers de mots, beaucoup trop peu pour apprendre des vecteurs corrects.

Par rapport à TF-IDF, deux mots différents mais proches (« photo » / « image ») ont des vecteurs proches. Par
rapport à SBERT, un mot a **toujours le même vecteur**, l'ordre des mots est perdu dans la moyenne et la négation
disparaît. Petite démonstration :"""),
    code("""# fastText seulement si les vecteurs ont été téléchargés (python scripts/download_fasttext.py)
fasttext = build_fasttext_encoder(ref) if FASTTEXT_VECTORS_PATH.exists() else None
encodeurs = [(nom, enc) for nom, enc in [("SBERT", sbert), ("fastText", fasttext), ("TF-IDF", tfidf)]
             if enc is not None]
paires = [("Je maîtrise Spark", "Je ne maîtrise pas Spark"),
          ("Le chien a mordu le facteur", "Le facteur a mordu le chien"),
          ("Je repère des défauts sur des photos", "Je fais de la vision par ordinateur")]
lignes = []
for a, b in paires:
    ligne = {"phrase A": a, "phrase B": b}
    for nom, enc in encodeurs:
        va, vb = enc.encode([a, b])
        ligne[nom] = round(float(va @ vb), 3)
    lignes.append(ligne)
if fasttext is None:
    print("Vecteurs fastText absents : lancez python scripts/download_fasttext.py")
pd.DataFrame(lignes)"""),
    md("""**Lecture** : pour fastText, « je maîtrise » et « je ne maîtrise pas » donnent le même vecteur (« ne » et
« pas » sont des mots vides) et inverser les mots ne change rien à la moyenne. SBERT fait la différence pour la
négation, mais à peine pour l'ordre des mots : lui non plus n'est pas parfait, d'où nos **règles de polarité**
(§3). Sur « défauts sur des photos » / « vision par ordinateur », fastText trouve une proximité que TF-IDF ne voit
pas du tout.

**Sensibilité au contexte** — le mot « modèle » change de sens :"""),
    code("""ctx = ["J'ai entraîné un modèle de classification sur les données clients.",
       "J'ai rédigé un modèle de contrat pour le service juridique."]
pd.Series(cosine_matrix(sbert.encode(ctx), sbert.encode([ref.competency("C11").text]))[:, 0].round(3), index=ctx,
          name="cos avec « Apprentissage supervisé »")"""),

    md("""## 5. Calibration du cosinus

Le cosinus SBERT n'est pas une probabilité : deux phrases sans rapport ont souvent un cosinus de 0,2–0,3. On
mesure deux distributions sur les phrases du **jeu de développement** :

* le cosinus de **toutes** les paires phrase × compétence (majoritairement non pertinentes → bruit de fond) ;
* le cosinus de la **meilleure** compétence de chaque phrase (correspondance franche).

Règle non supervisée (aucune étiquette utilisée) : τ0 = 75e centile des paires, τ1 = 75e centile des
meilleures correspondances, puis `s_c = clip((r_c − τ0)/(τ1 − τ0), 0, 1)`."""),
    code("""from skillmatch.evaluation import calibration_statistics
stats = calibration_statistics(matcher, dev_profiles)
fig = go.Figure()
fig.add_histogram(x=stats.all_pairs, name="toutes les paires", histnorm="probability density", opacity=.6,
                  nbinsx=40)
fig.add_histogram(x=stats.best_matches, name="meilleure compétence par phrase", histnorm="probability density",
                  opacity=.6, nbinsx=20)
for x, label in [(stats.floor, "τ0"), (stats.ceiling, "τ1")]:
    fig.add_vline(x=x, line_dash="dash", annotation_text=f"{label} = {x:.2f}")
fig.update_layout(barmode="overlay", height=380, title="Distributions des cosinus SBERT (jeu de développement)",
                  xaxis_title="cosinus")
fig.show()
print(f"τ0 = {stats.floor:.3f}   τ1 = {stats.ceiling:.3f}   (valeurs retenues dans config.py : {sbert.calibration})")"""),
    code("""# Contrôle « hors sujet » : la calibration garde un sens absolu aux scores
pd.DataFrame(EVAL["hors_sujet"]).T.rename(columns={
    "couverture": "hors sujet : couverture", "meilleur_metier": "hors sujet : 1er métier",
    "attendu_test_mediane": "test : score médian du bon métier",
    "attendu_test_forte": "test : bon métier en adéquation forte"}).round(2)"""),

    md("""## 6. Scoring pas à pas sur un profil

Formules (détaillées et justifiées dans `docs/ANALYSE_EXIGENCES.md` §5) :

1. `r_c = max_i cos(e(u_i), e(c))` — meilleure phrase-preuve pour chaque compétence
2. `s_c = clip((r_c − τ0)/(τ1 − τ0), 0, 1)` — calibration
3. `d_c = λ·x_c + (1−λ)·(L_b − 1)/4` — signal déclaratif (outil / question guidée + Likert), λ = 0,5
4. `S_c = α·s_c + (1−α)·d_c` avec α = 0,7 — **le texte libre domine**
5. `B_b = moyenne(S_c)` ; `Coverage = Σ W_b·B_b / Σ W_b` — **formule du sujet**
6. `Score_j = β·Cov_j + (1−β)·A_j` avec `Cov_j = Σ w·S_c / Σ w` (cœur = 2, complémentaire = 1), β = 0,8"""),
    code("""profil = dev_profiles[2]   # Sarah — NLP sur avis clients
responses = profil["responses"]
print(profil["label"], "→ métier attendu :", ref.job(profil["expected_job"]).title)
result = matcher.analyze(responses)
pd.DataFrame([{"question": e.question_id, "phrase-preuve": e.text} for e in result.evidence])"""),
    code("""# Étapes 1 à 4 : score de chaque compétence (10 meilleures)
cs = pd.DataFrame([{"compétence": ref.competency(k).name, "r_c (cos brut)": v.semantic_raw,
                    "s_c (calibré)": v.semantic, "d_c (déclaratif)": v.declared, "S_c": v.score,
                    "statut": v.status, "preuve": v.evidence.text if v.evidence else ""}
                   for k, v in result.competency_scores.items()])
cs.sort_values("S_c", ascending=False).head(10).round(3)"""),
    code("""# Étape 5 : couverture par bloc et couverture globale (formule du sujet)
cov = pd.Series({ref.block(k).name: v for k, v in result.block_coverage.items()}).round(3)
print(f"Couverture globale = {result.global_coverage:.3f}")
cov.sort_values(ascending=False)"""),
    code("""# Étape 6 : score par métier (couverture + affinité d'intérêt)
pd.DataFrame([{"métier": r.title, "couverture": r.coverage, "affinité": r.interest, "score": r.score,
               "niveau": r.level} for r in result.ranking]).round(3)"""),
    code("""# Vérification de la formule (6) sur le premier métier
top = result.ranking[0]
cfg = ScoringConfig()
calcul = cfg.coverage_weight * top.coverage + (1 - cfg.coverage_weight) * top.interest
print(f"{cfg.coverage_weight} × {top.coverage:.3f} + {1 - cfg.coverage_weight:.1f} × {top.interest:.3f} "
      f"= {calcul:.3f}  (score affiché = {top.score:.3f})")"""),

    md("""## 7. Recommandations et explications à base de règles

Les explications sont générées **par règles et modèles de texte** (`explanations.py`), sans IA générative :
chaque affirmation renvoie à un résultat chiffré (score, phrase-preuve et son cosinus, seuil)."""),
    code("""display(Markdown(f"**Synthèse du profil** — {result.profile_summary}"))
for i, rec in enumerate(result.top_recommendations, 1):
    display(Markdown(f"### {i}. {rec.title}\\n\\n{rec.explanation}"))"""),

    md("## 8. Visualisations (les mêmes fonctions que l'application)"),
    code("viz.radar_block_coverage(result, ref).show()"),
    code("viz.bar_job_ranking(result).show()"),
    code("viz.bar_job_competencies(result.top_recommendations[0], result, ref).show()"),
    md("""La **carte de similarité** montre d'où viennent les scores : chaque case est le cosinus entre une compétence
et une phrase réelle du candidat (P1, P2…)."""),
    code("""for i, e in enumerate(result.evidence, 1):
    print(f"P{i} : {e.text}")
viz.similarity_heatmap(result, ref).show()"""),
    md("""La **carte du sens** place les 8 domaines sur un cercle ; chaque texte est attiré vers les domaines dont il est
proche (cosinus avec le centre de chaque domaine, projection radiale « RadViz »). Les compétences du référentiel se
rangent près de leur domaine ; les phrases P1, P2… montrent vers où tire le parcours de la personne."""),
    code("viz.semantic_map(result, ref, matcher.competency_embeddings).show()"),

    md("""## 9. Évaluation sur un jeu de test annoté

**Protocole** (script reproductible : `python scripts/evaluate.py`, résultats complets dans
`docs/EVALUATION.md`) :

* **développement** — 12 profils de démonstration : servent *uniquement* à calibrer (τ0, τ1) et à caler les seuils ;
* **test** — jamais utilisé pour régler quoi que ce soit : 24 profils inédits (12 FR, 12 EN), 120 paraphrases
  (80 FR, 40 EN) rédigées **sans le vocabulaire du référentiel**, 20 phrases négatives ;
* métriques : Top-1, Top-3, **MRR** (moyenne de 1/rang), intervalles de confiance à 95 % par bootstrap.

### 9.1 Recherche de compétence sur les paraphrases (en direct : SBERT vs TF-IDF)"""),
    code("""from skillmatch.evaluation import MODES, evaluate_paraphrases, evaluate_profiles, mrr_ci, summarize_metrics
para = pd.read_csv(ROOT / "data" / "eval" / "paraphrases.csv")
lexical = SkillMatcher(ref, tfidf)
res_para = {name: evaluate_paraphrases(m, para) for name, m in [("SBERT", matcher), ("TF-IDF", lexical)]}
pd.DataFrame({name: {**summarize_metrics(df), "MRR IC 95 %": "{:.2f}–{:.2f}".format(*mrr_ci(df))}
              for name, df in res_para.items()}).T"""),
    code("""# Exemples où le lexical échoue et le sémantique réussit
cmp = res_para["SBERT"][["phrase", "attendu", "prédit", "rang"]].rename(columns={"prédit": "SBERT",
                                                                                "rang": "rang SBERT"})
cmp["TF-IDF"] = res_para["TF-IDF"]["prédit"]
cmp["rang TF-IDF"] = res_para["TF-IDF"]["rang"]
cmp[(cmp["rang SBERT"] == 1) & (cmp["rang TF-IDF"] > 1)].head(8)"""),
    md("### 9.2 Sept représentations comparées (même moteur, même formule, calibration propre à chacune)"),
    code("""enc = EVAL["encoders"]
names = list(enc)
mrr = [enc[n]["paraphrases"]["mrr"] for n in names]
lo = [enc[n]["paraphrases_mrr_ci"][0] for n in names]
hi = [enc[n]["paraphrases_mrr_ci"][1] for n in names]
colors = ["#3B6FD4" if "retenu" in n else "#A9B4C6" for n in names]
fig = go.Figure(go.Bar(x=mrr, y=names, orientation="h", marker_color=colors,
                       error_x=dict(type="data", symmetric=False, array=np.subtract(hi, mrr),
                                    arrayminus=np.subtract(mrr, lo)),
                       text=[f"{v:.2f}" for v in mrr], textposition="inside", insidetextanchor="start"))
fig.add_vline(x=0.11, line_dash="dot", annotation_text="hasard ≈ 0,11")
fig.update_layout(height=380, title="MRR sur 120 paraphrases (IC 95 %)", xaxis_range=[0, 0.8],
                  yaxis_autorange="reversed", margin=dict(l=10, r=10, t=50, b=10))
fig.show()
pd.DataFrame([{"encodeur": n, "famille": e["famille"], "taille": e["taille"],
               "MRR paraphrases FR": e["paraphrases_fr"]["mrr"], "MRR paraphrases EN": e["paraphrases_en"]["mrr"],
               "Top-1 profils test (complet)": e["profils_test"]["complet"]["top1"],
               "Top-1 profils test (texte seul)": e["profils_test"]["texte"]["top1"],
               "ms / profil": e["ms_par_profil"]} for n, e in enc.items()]).round(2)"""),
    md("""**Lecture.**

* **Sémantique ≫ lexical** sur les paraphrases : MRR 0,58 contre 0,22 pour TF-IDF, qui ne trouve aucun mot commun
  pour 51 phrases sur 120.
* **Le contexte compte** : la moyenne des vecteurs **fastText** français ne fait pas mieux que TF-IDF (0,24) et
  recule sur les profils en texte seul (Top-1 75 % contre 88 %) : elle perd les mots-clés précis sans gagner le
  contexte. Des vecteurs de mots entraînés pour la similarité (statiques multilingues, 0,47) font mieux, mais restent
  sous SBERT.
* **Le multilingue compte** : le MiniLM anglais du pseudo-code du sujet s'effondre sur les phrases françaises.
* **MPNet** fait à peine mieux (intervalles qui se chevauchent) pour un modèle 2,3× plus lourd et 3 à 4× plus lent :
  MiniLM multilingue est le meilleur compromis.
* Sur les **profils complets**, toutes les représentations trouvent le bon métier dans ≥ 92 % des cas : les noms
  d'outils sont des indices lexicaux forts. L'apport de SBERT porte sur les **formulations libres**, qui sont
  précisément le cas d'usage d'un questionnaire en langage naturel.

### 9.3 Profils de test en direct (encodeur retenu)"""),
    code("""rows = []
for name, m in [("SBERT", matcher), ("TF-IDF", lexical)]:
    for mode in MODES:
        rows.append({"encodeur": name, "mode": mode, **summarize_metrics(evaluate_profiles(m, test_profiles, mode))})
pd.DataFrame(rows).round(3)"""),
    code("""detail = evaluate_profiles(matcher, test_profiles, "complet")
detail[detail["rang"] > 1]   # les erreurs restantes"""),
    md("""Les deux erreurs sont des confusions défendables : un assistant documentaire RAG classé « Ingénieur NLP » avant
« Ingénieur IA générative » (métier jugé acceptable à l'annotation), une chercheuse en vision classée « Ingénieur
Computer Vision » avant « Chercheur en IA ».

### 9.4 Ablations : chaque choix de conception, mesuré"""),
    code("""pd.DataFrame({k: {"MRR complet": v["complet"]["mrr"], "Top-1 complet": v["complet"]["top1"],
                  "MRR texte seul": v["texte"]["mrr"], "Top-1 texte seul": v["texte"]["top1"]}
              for k, v in EVAL["ablations"].items()}).T.round(2)"""),
    md("""**Lecture honnête.** Retirer la calibration ou la segmentation améliore légèrement le *classement* sur ce petit
jeu (1 à 2 profils sur 24, dans l'intervalle de confiance). Nous les gardons pour l'**interprétabilité** :
sans calibration, l'échelle des scores est écrasée (contrôle hors sujet, § 5) et les seuils perdent leur sens ;
sans segmentation, impossible de citer la phrase-preuve exacte dans l'explication. L'agrégation par **max**
bat nettement la moyenne du pseudo-code du sujet en texte seul. Les règles de polarité ne changent pas le
classement des profils de test (qui ne contiennent pas de négation) mais suppriment 100 % des fausses preuves
sur le jeu de négations.

### 9.5 Sensibilité des poids α, β et du poids cœur (justification des valeurs)"""),
    code("""from plotly.subplots import make_subplots
labels = {"semantic_weight": "α (texte vs déclaratif)", "coverage_weight": "β (couverture vs aspirations)",
          "core_weight": "poids d'une compétence cœur"}
defaults = {"semantic_weight": 0.7, "coverage_weight": 0.8, "core_weight": 2.0}
fig = make_subplots(rows=1, cols=3, subplot_titles=list(labels.values()))
for i, (param, d) in enumerate(EVAL["sensibilite"].items(), start=1):
    fig.add_scatter(x=d["valeurs"], y=d["dev_mrr"], name="MRR dev", line_color="#A9B4C6", row=1, col=i,
                    showlegend=i == 1)
    fig.add_scatter(x=d["valeurs"], y=d["test_mrr"], name="MRR test", line_color="#3B6FD4", row=1, col=i,
                    showlegend=i == 1)
    fig.add_vline(x=defaults[param], line_dash="dash", line_color="#C9504B", row=1, col=i)
fig.update_yaxes(range=[0.8, 1.01])
fig.update_layout(height=360, title="MRR quand un seul paramètre varie (trait rouge = valeur retenue)")
fig.show()"""),
    md("""* **α** : plateau de 0,2 à 0,8 ; texte seul (α = 1) ou déclaratif seul (α = 0) font moins bien → les deux
  signaux sont complémentaires, α = 0,7 laisse la priorité au texte (preuves) sans perdre en précision.
* **β** : sans aspirations (β = 1) on perd des profils ambigus ; aspirations seules (β = 0) bien pire → β = 0,8.
* **Poids cœur** : 1 (pas de distinction) fait chuter le Top-1 ; dès 1,5 c'est stable → 2.

### 9.6 Seuils"""),
    code("""display(Markdown("**Compétences** — texte seul, paraphrases de test (paires positives vs négatives) :"))
display(pd.DataFrame(EVAL["seuils_competences"]).round(3))
display(Markdown("**Métiers** — score du métier attendu vs métiers non pertinents (4e et au-delà) :"))
pd.DataFrame(EVAL["seuils_metiers"]).T.round(2)"""),
    md("""Le seuil d'adéquation **partielle (0,40)** laisse ≥ 94 % des métiers non pertinents en dessous et 100 % des
métiers attendus au-dessus, sur le jeu de développement comme sur le jeu de test. Pour les compétences, un statut
« acquise » obtenu par le texte seul exige une preuve nette (précision ≈ 76 %) ; les réponses déclaratives
complètent.

## 10. Bonus : RAG et LLM local vérifié (facultatif)

* **Bonus C — RAG** : le référentiel est découpé en 60 passages citables (`B05`, `C11`, `J03`), encodés avec le
  même SBERT et indexés dans **FAISS**. Les passages récupérés servent de sources au LLM, ou s'affichent tels quels.
* **Bonus A — explication par LLM local** (Ollama ou llama.cpp, gratuit, hors ligne) : le LLM reçoit le profil,
  les scores (qualitatifs), la recommandation, les critères et les sources. **Il n'écrit aucun chiffre** : il
  cite `[C11]`, `[J03]`, `[P2]` et le code insère les valeurs exactes du moteur. Un vérificateur déterministe
  rejette tout texte non conforme → une relance → sinon **repli** sur l'explication à base de règles.
* L'application reste **100 % fonctionnelle sans LLM** (exigence du sujet)."""),
    code("""from skillmatch.llm import detect_llm, explain_with_llm, explanation_facts, verify_generation
from skillmatch.rag import ReferenceIndex
index = ReferenceIndex(ref, sbert)
print("Index :", index.backend, "—", len(index.passages), "passages")
pd.DataFrame([{"id": h.passage.doc_id, "type": h.passage.kind, "titre": h.passage.title, "cos": round(h.score, 3)}
              for h in index.search("Qu'est-ce qui distingue un Data Engineer d'un ingénieur MLOps ?", k=5)])"""),
    code("""# Ce que le LLM reçoit pour expliquer la 1re recommandation (aucun chiffre, des identifiants citables)
rec = result.top_recommendations[0]
facts, allowed, sources = explanation_facts(result, rec, ref, index)
print(facts[:1600], "…")"""),
    code("""# Le vérificateur en action sur une réponse fautive (chiffre inventé, identifiant inconnu)
mauvaise = f"Le métier [{rec.job_id}] vous correspond à 95 % grâce à [C99], c'est un choix évident pour vous."
verify_generation(mauvaise, allowed, ref, (rec.job_id, rec.title))"""),
    code("""# Génération réelle si un LLM local tourne (sinon : repli automatique, l'explication à base de règles fait foi)
client = detect_llm()
answer = explain_with_llm(result, rec, ref, index, client)
print("LLM :", answer.model or "aucun (repli)", "| vérifié :", answer.verified, "| problèmes :", answer.problems)
display(Markdown(answer.text))"""),

    md("""## 11. Difficultés rencontrées et solutions

| Difficulté | Constat (mesuré) | Solution retenue |
|---|---|---|
| Un paragraphe entier « moyenne » ses idées | une réponse SQL + Docker n'était proche d'aucune des deux | segmentation en phrases et en propositions coordonnées |
| Cosinus jamais nul entre textes sans rapport | bruit de fond ≈ 0,2–0,33 | calibration (τ0, τ1) mesurée sur le jeu de développement |
| Négations prises pour des preuves | 70 % des phrases négatives créaient une preuve (cos moyen 0,39) | règles de polarité transparentes : 0 % |
| « J'aimerais faire du NLP » n'est pas une compétence | les aspirations gonflaient les scores | question d'aspirations séparée + intentions reversées dans l'affinité |
| Réponses mêlant français et anglais | MiniLM anglais du sujet : MRR FR 0,34 | SBERT **multilingue** : MRR FR 0,55 |
| Les vecteurs de mots suffisent-ils ? | fastText français moyenné : MRR 0,24 (≈ TF-IDF) | modèle contextuel de phrases ; fastText gardé comme comparaison |
| Seuils globaux du sujet (≥ 0,7 → Data Scientist) | un expert NLP serait « Entry-level » | score **par métier** (couverture pondérée cœur/complémentaire) → top 3 |
| Prouver que l'analyse est sémantique | les profils complets contiennent des noms d'outils | jeu de 120 paraphrases sans vocabulaire commun + baseline TF-IDF branchée sur le même moteur |
| Évaluer sans sur-apprendre | réglages sur les profils de démo | jeu de **test séparé**, jamais utilisé pour régler ; IC bootstrap |
| LLM qui invente des chiffres | risque d'hallucination | contrat de citation, vérification, repli sans IA |
| Lisibilité sur téléphone | radar tronqué, carte de similarité illisible | libellés coupés, carte transposée, panneau phrase → compétence |

## 12. Limites et perspectives

* Jeux d'évaluation **construits par l'équipe** et de petite taille : ils comparent des approches mais ne
  mesurent pas une performance réelle → collecter de vraies réponses (déjà stockées en JSON/CSV par l'application).
* Les règles de polarité sont des expressions régulières : elles couvrent les tournures courantes (FR/EN), pas
  l'ironie ni les négations lointaines → piste : un petit modèle NLI.
* Certaines paraphrases restent difficiles (un assistant RAG décrit sans le mot « LLM ») → enrichir les
  descriptions du référentiel ou passer à un modèle plus grand si le matériel le permet.
* Référentiel extensible : brancher l'intégralité du ROME / de l'ESCO (l'index FAISS est prévu pour passer à
  l'échelle)."""),
]



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-exec", action="store_true", help="ne pas exécuter le notebook")
    args = parser.parse_args()

    nb = new_notebook(cells=CELLS, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    })
    if not args.no_exec:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=900, kernel_name="python3",
                       resources={"metadata": {"path": str(OUTPUT.parent)}}).execute()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUTPUT)
    print(f"Notebook écrit : {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
