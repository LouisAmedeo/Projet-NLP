"""Évaluation reproductible du moteur SkillMatch.

Usage :
    python scripts/evaluate.py             # tous les encodeurs (≈ 2,5 Go de modèles au 1er lancement)
    python scripts/evaluate.py --rapide    # TF-IDF + SBERT retenu seulement

fastText (vecteurs de mots français) n'est testé que si ses vecteurs ont été
téléchargés au préalable : python scripts/download_fasttext.py (≈ 500 Mo, hors Git).

Écrit `docs/EVALUATION.md` (tableaux commentés) et `docs/evaluation_results.json`
(chiffres bruts, relus par le notebook et les diapositives).

Protocole :
* jeu de DÉVELOPPEMENT — 12 profils de démonstration (`data/demo_profiles.json`) :
  sert uniquement à calibrer (τ0, τ1) de chaque encodeur et à caler les seuils ;
* jeu de TEST — jamais utilisé pour régler quoi que ce soit :
  24 profils inédits (`data/eval/test_profiles.json`, 12 FR + 12 EN),
  120 paraphrases (`data/eval/paraphrases.csv`, 80 FR + 40 EN),
  20 phrases négatives (`data/eval/negations.csv`).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skillmatch import (  # noqa: E402
    SentenceTransformerEncoder,
    SkillMatcher,
    build_fasttext_encoder,
    build_tfidf_encoder,
    load_demo_profiles,
    load_reference,
    load_test_profiles,
)
from skillmatch.config import DEFAULT_MODEL_NAME, FASTTEXT_VECTORS_PATH, SBERT_CALIBRATION  # noqa: E402
from skillmatch.evaluation import (  # noqa: E402
    MODES,
    REFERENCE_TEXT_MODES,
    calibrate_encoder,
    competency_threshold_table,
    evaluate_negations,
    evaluate_paraphrases,
    evaluate_profiles,
    job_score_distribution,
    mrr_ci,
    sensitivity,
    summarize_metrics,
    time_per_profile,
    with_reference_text,
)

OUTPUT_MD = ROOT / "docs" / "EVALUATION.md"
OUTPUT_JSON = ROOT / "docs" / "evaluation_results.json"
CHOSEN = "SBERT multilingue MiniLM (retenu)"

# Encodeurs comparés : (nom affiché, fabrique, taille du modèle, famille).
# La fabrique est appelée au moment voulu : un seul modèle en mémoire à la fois.
ENCODERS = [
    ("TF-IDF (lexical)", None, "—", "lexical : mots identiques"),
    ("fastText FR (vecteurs de mots)", "fasttext", "360 Mo",
     "embeddings de mots fastText français, moyenne pondérée par l'IDF, sans contexte"),
    ("Vecteurs de mots statiques multilingues",
     dict(model_name="sentence-transformers/static-similarity-mrl-multilingual-v1"),
     "435 Mo", "embeddings de mots entraînés pour la similarité, moyennés, sans contexte"),
    ("SBERT anglais MiniLM-L6 (sujet)", dict(model_name="sentence-transformers/all-MiniLM-L6-v2"),
     "91 Mo", "contextuel, entraîné sur l'anglais (pseudo-code du sujet)"),
    (CHOSEN, dict(model_name=DEFAULT_MODEL_NAME), "471 Mo", "contextuel multilingue, 12 couches, dim. 384"),
    ("E5 multilingue small", dict(model_name="intfloat/multilingual-e5-small", prefix="query: "),
     "471 Mo", "contextuel multilingue (E5), dim. 384"),
    ("SBERT multilingue MPNet", dict(model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),
     "1,1 Go", "contextuel multilingue, 12 couches, dim. 768"),
]
QUICK = {"TF-IDF (lexical)", CHOSEN}

# Contrôle « hors sujet » : des réponses sans aucun rapport avec la data. Un score
# interprétable doit rester proche de 0 ; il mesure l'utilité de la calibration.
OFF_TOPIC = [
    "Je cuisine des plats italiens pour ma famille le week-end. J'adore préparer les pâtes fraîches.",
    "Je joue au football dans un club amateur depuis dix ans. Nous nous entraînons deux fois par semaine.",
    "I love gardening and growing tomatoes on my balcony. I also enjoy long walks with my dog.",
]


def pct(x: float) -> str:
    return f"{x:.0%}"


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Tableau Markdown."""
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *["| " + " | ".join(map(str, r)) + " |" for r in rows], ""]


def build_matcher(reference, factory) -> SkillMatcher:
    """Crée le moteur avec l'encodeur demandé (TF-IDF, fastText ou un modèle sentence-transformers)."""
    if factory is None:
        encoder = build_tfidf_encoder(reference)
    elif factory == "fasttext":
        encoder = build_fasttext_encoder(reference)
    else:
        encoder = SentenceTransformerEncoder(**factory)
    return SkillMatcher(reference, encoder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rapide", action="store_true", help="TF-IDF + SBERT retenu seulement")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    # --- Étape 1 : chargement des données ------------------------------------
    reference = load_reference()
    dev = load_demo_profiles()
    test = load_test_profiles()
    paraphrases = pd.read_csv(ROOT / "data" / "eval" / "paraphrases.csv")
    negations = pd.read_csv(ROOT / "data" / "eval" / "negations.csv")
    results: dict = {"encoders": {}, "n": {"dev": len(dev), "test": len(test),
                                           "paraphrases": len(paraphrases), "negations": len(negations)}}

    # --- Étape 2 : comparaison des encodeurs (même moteur, même formule) -------
    chosen_matcher = None
    for name, factory, size, family in ENCODERS:
        if args.rapide and name not in QUICK:
            continue
        if factory == "fasttext" and not FASTTEXT_VECTORS_PATH.exists():
            print("→ fastText ignoré : lancez python scripts/download_fasttext.py pour l'inclure")
            continue
        print(f"→ {name}", flush=True)
        matcher = build_matcher(reference, factory)
        tau = calibrate_encoder(matcher, dev)          # calibration sur le DEV uniquement
        if name == CHOSEN:
            # L'application utilise les valeurs arrondies de config.py : on évalue ce que l'utilisateur obtient.
            matcher.encoder.calibration = SBERT_CALIBRATION
        para = evaluate_paraphrases(matcher, paraphrases)
        para["lang"] = paraphrases["lang"].to_numpy()
        entry = {
            "taille": size, "famille": family, "calibration": tau,
            "paraphrases": summarize_metrics(para), "paraphrases_mrr_ci": mrr_ci(para),
            "paraphrases_fr": summarize_metrics(para[para["lang"] == "fr"]),
            "paraphrases_en": summarize_metrics(para[para["lang"] == "en"]),
            "paraphrases_sans_mot_commun": None,
            "profils_test": {m: summarize_metrics(evaluate_profiles(matcher, test, m)) for m in MODES},
            "profils_test_texte_mrr_ci": mrr_ci(evaluate_profiles(matcher, test, "texte")),
            "profils_dev": {m: summarize_metrics(evaluate_profiles(matcher, dev, m)) for m in MODES},
            "ms_par_profil": round(time_per_profile(matcher, test), 1),
        }
        if factory is None:
            entry["paraphrases_sans_mot_commun"] = int((para["cos"] == 0).sum())
        results["encoders"][name] = entry
        if name == CHOSEN:
            chosen_matcher, chosen_para = matcher, para
        else:
            del matcher
            gc.collect()

    m = chosen_matcher
    # --- Étape 3 : ablations du pipeline (encodeur retenu, profils de test) -----
    print("→ ablations", flush=True)
    variants = {
        "pipeline complet (retenu)": {},
        "sans segmentation (1 vecteur par réponse)": {"segment_sentences": False},
        "agrégation moyenne au lieu du max": {"aggregation": "mean"},
        "sans calibration (cosinus brut)": {"use_calibration": False},
        "sans règles de polarité": {"filter_polarity": False},
    }
    results["ablations"] = {}
    for label, change in variants.items():
        cfg = replace(m.config, **change)
        results["ablations"][label] = {mode: summarize_metrics(evaluate_profiles(m, test, mode, cfg))
                                       for mode in ("complet", "texte")}
    results["texte_reference"] = {}
    for mode in REFERENCE_TEXT_MODES:
        clone = with_reference_text(m, mode)
        results["texte_reference"][mode] = {
            "paraphrases": summarize_metrics(evaluate_paraphrases(clone, paraphrases)),
            "profils_texte": summarize_metrics(evaluate_profiles(clone, test, "texte")),
        }

    # Contrôle hors sujet : couverture et meilleur score métier, avec et sans calibration.
    from skillmatch import UserResponses
    results["hors_sujet"] = {}
    for label, change in [("avec calibration (retenu)", {}), ("sans calibration", {"use_calibration": False})]:
        cfg = replace(m.config, **change)
        runs = [m.analyze(UserResponses(open_answers={"q_experience": t}), cfg) for t in OFF_TOPIC]
        expected = [next(x.score for x in m.analyze(p["responses"], cfg).ranking if x.job_id == p["expected_job"])
                    for p in test]
        results["hors_sujet"][label] = {"couverture": float(np.mean([r.global_coverage for r in runs])),
                                        "meilleur_metier": float(np.mean([r.ranking[0].score for r in runs])),
                                        "attendu_test_mediane": float(np.median(expected)),
                                        "attendu_test_forte": float(np.mean([x >= m.config.strong_match
                                                                             for x in expected]))}

    # --- Étape 4 : négations ------------------------------------------------------
    neg_on = evaluate_negations(m, negations)
    neg_off = evaluate_negations(m, negations, replace(m.config, filter_polarity=False))
    results["negations"] = {
        "sans_regles": {"preuves_creees": float(neg_off["preuve_créée"].mean()),
                        "semantique_moyenne": float(neg_off["sémantique"].mean()),
                        "cos_moyen": float(neg_off["cos"].mean())},
        "avec_regles": {"preuves_creees": float(neg_on["preuve_créée"].mean()),
                        "semantique_moyenne": float(neg_on["sémantique"].mean())},
    }

    # --- Étape 5 : sensibilité des poids (dev ET test) -----------------------------
    print("→ sensibilité", flush=True)
    grid = {"semantic_weight": [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "coverage_weight": [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0],
            "core_weight": [1.0, 1.5, 2.0, 3.0, 4.0]}
    results["sensibilite"] = {}
    for param, values in grid.items():
        d = sensitivity(m, dev, param, values)
        t = sensitivity(m, test, param, values)
        results["sensibilite"][param] = {"valeurs": values, "dev_mrr": d["mrr"].round(3).tolist(),
                                         "test_mrr": t["mrr"].round(3).tolist(),
                                         "test_top1": t["top1"].round(3).tolist()}

    # --- Étape 6 : seuils ----------------------------------------------------------
    thr = competency_threshold_table(m, paraphrases, [0.2, 0.3, 0.35, 0.45, 0.5, 0.6])
    results["seuils_competences"] = thr.round(3).to_dict(orient="records")
    dist_dev, dist_test = job_score_distribution(m, dev), job_score_distribution(m, test)

    def describe(d):
        return {"attendu_min": float(d["attendu"].min()), "attendu_mediane": float(np.median(d["attendu"])),
                "non_pertinents_mediane": float(np.median(d["non_pertinents"])),
                "non_pertinents_p90": float(np.percentile(d["non_pertinents"], 90)),
                "non_pertinents_sous_040": float((d["non_pertinents"] < 0.40).mean()),
                "attendu_sous_040": float((d["attendu"] < 0.40).mean())}
    results["seuils_metiers"] = {"dev": describe(dist_dev), "test": describe(dist_test)}

    # --- Étape 7 : détail des profils de test (pour le notebook) ----------------------
    detail = evaluate_profiles(m, test, "complet")
    results["detail_test"] = detail.to_dict(orient="records")

    OUTPUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    write_markdown(results, detail, chosen_para)
    print(f"→ écrit {OUTPUT_MD.relative_to(ROOT)} et {OUTPUT_JSON.relative_to(ROOT)}")


def write_markdown(r: dict, detail: pd.DataFrame, para: pd.DataFrame) -> None:
    n = r["n"]
    enc = r["encoders"]
    L = ["# Résultats d'évaluation", "",
         "*Fichier généré par `python scripts/evaluate.py` — ne pas éditer à la main.*", "",
         "## 1. Protocole", "",
         f"- **Développement** : {n['dev']} profils de démonstration. Servent *uniquement* à calibrer (τ0, τ1) "
         "de chaque encodeur (règle des centiles, §2) et à caler les seuils d'adéquation.",
         f"- **Test** (jamais utilisé pour régler quoi que ce soit) : {n['test']} profils inédits "
         f"(moitié français, moitié anglais), {n['paraphrases']} paraphrases (80 FR, 40 EN) "
         f"et {n['negations']} phrases négatives.",
         "- Métriques : **Top-1** (bon métier/compétence en tête), **Top-3**, **MRR** (moyenne de 1/rang), "
         "**Top-1 tolérant** (le premier métier est l'attendu ou un métier jugé défendable lors de l'annotation, "
         "ex. ML Engineer ↔ MLOps). Intervalles de confiance à 95 % par bootstrap (2 000 tirages).",
         "- Modes d'ablation des réponses : *complet* (tout), *texte* (texte libre seul, sans Likert, outils ni "
         "questions guidées), *preuves* (descriptions d'expériences seules, sans aspirations).", ""]

    L += ["## 2. Calibration du cosinus (jeu de développement)", "",
          "τ0 = 75e centile de toutes les paires phrase × compétence (bruit de fond) ; "
          "τ1 = 75e centile du meilleur cosinus de chaque phrase (correspondance franche). "
          "Règle non supervisée : elle n'utilise aucune étiquette.", ""]
    L += table(["Encodeur", "τ0", "τ1"], [[k, f"{v['calibration'][0]:.3f}", f"{v['calibration'][1]:.3f}"]
                                          for k, v in enc.items()])

    L += ["## 3. Recherche de compétence sur les paraphrases (test)", "",
          "Chaque phrase décrit une compétence **sans reprendre le vocabulaire du référentiel** ; on classe les "
          "40 compétences par similarité cosinus (hasard : Top-1 = 2,5 %, MRR ≈ 0,11). "
          "C'est le test le plus direct de la capacité *sémantique*.", ""]
    rows = []
    for k, v in enc.items():
        p, lo_hi = v["paraphrases"], v["paraphrases_mrr_ci"]
        rows.append([f"**{k}**" if k == CHOSEN else k, v["famille"], pct(p["top1"]), pct(p["top3"]),
                     f"{p['mrr']:.2f} [{lo_hi[0]:.2f}–{lo_hi[1]:.2f}]",
                     f"{v['paraphrases_fr']['mrr']:.2f}", f"{v['paraphrases_en']['mrr']:.2f}"])
    L += table(["Encodeur", "Famille", "Top-1", "Top-3", "MRR [IC 95 %]", "MRR FR", "MRR EN"], rows)
    tf = enc.get("TF-IDF (lexical)", {})
    if tf.get("paraphrases_sans_mot_commun") is not None:
        L += [f"TF-IDF ne trouve **aucun mot commun** avec le référentiel pour "
              f"{tf['paraphrases_sans_mot_commun']} phrases sur {n['paraphrases']}.", ""]

    L += ["## 4. Recommandation de métier sur les profils de test", ""]
    rows = []
    for k, v in enc.items():
        for mode in MODES:
            s = v["profils_test"][mode]
            ci = f" [{v['profils_test_texte_mrr_ci'][0]:.2f}–{v['profils_test_texte_mrr_ci'][1]:.2f}]" \
                if mode == "texte" else ""
            rows.append([f"**{k}**" if k == CHOSEN else k, mode, pct(s["top1"]), pct(s["top1_tolerant"]),
                         pct(s["top3"]), f"{s['mrr']:.2f}{ci}"])
    L += table(["Encodeur", "Mode", "Top-1", "Top-1 tolérant", "Top-3", "MRR"], rows)
    L += ["Temps d'analyse d'un profil (CPU, cache vidé) et taille du modèle :", ""]
    L += table(["Encodeur", "Taille", "ms / profil"], [[k, v["taille"], v["ms_par_profil"]] for k, v in enc.items()])

    L += ["## 5. Ablations du pipeline (encodeur retenu, profils de test)", "",
          "Chaque ligne retire **un seul** choix de conception ; le reste est identique.", ""]
    rows = [[k, f"{v['complet']['mrr']:.2f}", pct(v["complet"]["top1"]), f"{v['texte']['mrr']:.2f}",
             pct(v["texte"]["top1"])] for k, v in r["ablations"].items()]
    L += table(["Variante", "MRR complet", "Top-1 complet", "MRR texte seul", "Top-1 texte seul"], rows)
    hs = r["hors_sujet"]
    L += ["**Contrôle hors sujet** (3 profils parlant de cuisine, de football, de jardinage) : un score "
          "interprétable doit rester proche de 0.", ""]
    L += table(["Variante", "Hors sujet : couverture", "Hors sujet : 1er métier",
                "Test : score médian du bon métier", "Test : bon métier en « adéquation forte »"],
               [[k, pct(v["couverture"]), pct(v["meilleur_metier"]), pct(v["attendu_test_mediane"]),
                 pct(v["attendu_test_forte"])] for k, v in hs.items()])
    L += ["**Lecture** : sans calibration, le classement des métiers est aussi bon, voire meilleur sur ce petit jeu "
          "(écart de 1 à 2 profils sur 24, dans l'intervalle de confiance), car les cosinus faibles restent "
          "informatifs pour départager deux métiers voisins. Mais les scores perdent leur sens absolu : l'échelle "
          "est écrasée (un texte hors sujet n'est plus à 0, le bon métier n'atteint presque jamais le seuil "
          "« adéquation forte ») et les statuts « acquise » / « partielle » deviennent arbitraires. "
          "La calibration est conservée pour l'**interprétabilité** ; le coût en "
          "classement est mesuré ici plutôt que caché. Même raisonnement pour la segmentation : elle permet de "
          "citer la phrase-preuve exacte dans l'explication, pour un écart de classement non significatif.", ""]
    L += ["Texte encodé pour représenter une compétence :", ""]
    rows = [[k, f"{v['paraphrases']['mrr']:.2f}", pct(v["paraphrases"]["top1"]), f"{v['profils_texte']['mrr']:.2f}"]
            for k, v in r["texte_reference"].items()]
    L += table(["Texte de la compétence", "MRR paraphrases", "Top-1 paraphrases", "MRR profils (texte)"], rows)

    ng = r["negations"]
    L += ["## 6. Phrases négatives", "",
          f"Sur {n['negations']} phrases du type « Je n'ai jamais écrit de requête SQL », le cosinus moyen avec la "
          f"compétence visée vaut **{ng['sans_regles']['cos_moyen']:.2f}** : sans traitement, "
          f"**{ng['sans_regles']['preuves_creees']:.0%}** d'entre elles créent une preuve de compétence "
          f"(score sémantique moyen {ng['sans_regles']['semantique_moyenne']:.2f}). Avec les règles de polarité, "
          f"**{ng['avec_regles']['preuves_creees']:.0%}**.", ""]

    L += ["## 7. Sensibilité des poids (MRR, mode complet)", "",
          "Le paramètre varie seul, les autres gardent leur valeur par défaut "
          "(α = 0,7 ; β = 0,8 ; poids cœur = 2).", ""]
    names = {"semantic_weight": "α (texte libre vs déclaratif)", "coverage_weight": "β (couverture vs aspirations)",
             "core_weight": "poids d'une compétence cœur"}
    for param, d in r["sensibilite"].items():
        L += [f"**{names[param]}**", ""]
        L += table(["valeur", *[str(v) for v in d["valeurs"]]],
                   [["MRR dev", *[f"{x:.2f}" for x in d["dev_mrr"]]],
                    ["MRR test", *[f"{x:.2f}" for x in d["test_mrr"]]],
                    ["Top-1 test", *[pct(x) for x in d["test_top1"]]]])

    L += ["## 8. Justification des seuils", "",
          "**Compétences** (texte seul, S_c = α·s_c, paraphrases de test) : part des paires positives "
          "(la compétence décrite) et négatives (les 39 autres) qui dépassent chaque seuil.", ""]
    L += table(["Seuil sur S_c", "Positives au-dessus", "Négatives au-dessus", "Précision"],
               [[f"{x['seuil']:.2f}", pct(x["positives au-dessus"]), f"{x['négatives au-dessus']:.1%}",
                 pct(x["précision"])] for x in r["seuils_competences"]])
    sm = r["seuils_metiers"]
    L += ["**Métiers** : distribution du score du métier attendu et des métiers non pertinents "
          "(classés 4e et au-delà).", ""]
    L += table(["Jeu", "attendu : min", "attendu : médiane", "non pertinents : médiane", "non pertinents : P90",
                "non pertinents < 0,40", "attendu < 0,40"],
               [[k, f"{v['attendu_min']:.2f}", f"{v['attendu_mediane']:.2f}", f"{v['non_pertinents_mediane']:.2f}",
                 f"{v['non_pertinents_p90']:.2f}", pct(v["non_pertinents_sous_040"]), pct(v["attendu_sous_040"])]
                for k, v in sm.items()])

    L += ["## 9. Détail des profils de test (encodeur retenu, mode complet)", ""]
    L += table(["Profil", "Attendu", "Rang", "Top-1 tolérant", "Top 3 proposé"],
               [[d["profil"], d["attendu"], d["rang"], "oui" if d["tolerant"] else "non", d["top3"]]
                for d in r["detail_test"]])
    miss = para.sort_values("rang", ascending=False).head(6)
    L += ["Paraphrases les plus difficiles pour l'encodeur retenu :", ""]
    L += table(["Phrase", "Attendu", "Prédit", "Rang"],
               [[x.phrase, x.attendu, x.prédit, x.rang] for x in miss.itertuples()])

    OUTPUT_MD.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
