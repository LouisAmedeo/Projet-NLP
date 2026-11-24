"""Fonctions pour évaluer le système : calibration, métriques, ablations et sensibilité.

On s'en sert dans scripts/evaluate.py (qui écrit docs/EVALUATION.md) et dans le notebook.

Le protocole (voir docs/EVALUATION.md) :
* jeu de développement = les 12 profils de démo : il sert seulement à calibrer
  (tau0, tau1) et à choisir les seuils ;
* jeu de test = 24 profils inédits + 120 paraphrases + 20 phrases négatives : on ne
  s'en sert jamais pour régler quoi que ce soit, il mesure si le système généralise.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .config import ScoringConfig
from .encoders import cosine_matrix
from .matcher import SkillMatcher
from .schemas import UserResponses

# Les modes d'évaluation, du plus complet au plus strict.
MODES = {
    "complet": "toutes les réponses",
    "texte": "texte libre seul (sans Likert, outils ni questions guidées)",
    "preuves": "preuves de compétences seules (texte libre sans aspirations ni domaines d'intérêt)",
}


def ablate(responses: UserResponses, mode: str) -> UserResponses:
    """Enlève certains types de réponses pour voir ce que le texte libre apporte tout seul.

    * "complet" : on ne touche à rien
    * "texte" : on enlève le Likert, les outils et les questions oui/non
    * "preuves" : en plus, on enlève les envies et les domaines d'intérêt.
      Il ne reste que la description des expériences et des projets.
    """
    if mode == "complet":
        return responses
    if mode not in MODES:
        raise ValueError(f"Mode inconnu : {mode}")
    stripped = replace(responses, likert={}, guided={}, tools=[])
    if mode == "preuves":
        stripped = replace(stripped, interest_blocks=[],
                           open_answers={k: v for k, v in responses.open_answers.items() if k != "q_aspiration"})
    return stripped


# Calibration
@dataclass(frozen=True)
class CalibrationStats:
    all_pairs: np.ndarray       # cosinus de toutes les paires phrase/compétence
    best_matches: np.ndarray    # cosinus de la meilleure compétence pour chaque phrase
    floor: float                # tau0 proposé
    ceiling: float              # tau1 proposé


def calibration_statistics(matcher: SkillMatcher, profiles: list[dict],
                           floor_pct: float = 75, ceiling_pct: float = 75) -> CalibrationStats:
    """Calcule tau0 et tau1 en regardant les cosinus qu'on obtient vraiment.

    tau0 = 75e centile de toutes les paires : au-dessus, on bat le bruit de fond
    de 3 paires sur 4. tau1 = 75e centile de la meilleure compétence de chaque
    phrase : c'est le niveau d'une vraie correspondance.
    """
    all_pairs, best = [], []
    for profile in profiles:
        evidence = matcher.extract_evidence(profile["responses"])  # mêmes règles que l'analyse
        if not evidence:
            continue
        sim = cosine_matrix(matcher.encoder.encode([e.text for e in evidence]), matcher.competency_embeddings)
        all_pairs.append(sim.ravel())
        best.append(sim.max(axis=1))
    all_arr, best_arr = np.concatenate(all_pairs), np.concatenate(best)
    return CalibrationStats(all_arr, best_arr,
                            float(np.percentile(all_arr, floor_pct)),
                            float(np.percentile(best_arr, ceiling_pct)))


# Qualité des recommandations
def evaluate_profiles(matcher: SkillMatcher, profiles: list[dict], mode: str = "complet",
                      config: ScoringConfig | None = None) -> pd.DataFrame:
    """Pour chaque profil annoté, à quelle place arrive le métier attendu (dans le mode donné).

    La colonne "tolerant" est vraie si le métier classé premier est le métier attendu
    ou un des métiers qu'on juge défendables (acceptable_jobs).
    """
    rows = []
    for profile in profiles:
        responses = ablate(profile["responses"], mode)
        result = matcher.analyze(responses, config)
        ranked = [r.job_id for r in result.ranking]
        expected = profile["expected_job"]
        acceptable = {expected, *profile.get("acceptable_jobs", [])}
        rows.append({
            "profil": profile["label"],
            "attendu": expected,
            "rang": ranked.index(expected) + 1,
            "tolerant": ranked[0] in acceptable,
            "top3": ", ".join(r.title for r in result.ranking[:3]),
            "score_attendu": round(next(r.score for r in result.ranking if r.job_id == expected), 3),
        })
    return pd.DataFrame(rows)


def evaluate_paraphrases(matcher: SkillMatcher, paraphrases: pd.DataFrame) -> pd.DataFrame:
    """Test avec des paraphrases : des phrases qui n'utilisent aucun mot du référentiel.

    Pour chaque phrase, on classe les 40 compétences par cosinus et on regarde
    à quelle place arrive la bonne. C'est le meilleur test pour voir si un
    encodeur comprend vraiment le sens.

    Args:
        paraphrases: tableau avec les colonnes competency_id et sentence.
    """
    emb = matcher.encoder.encode(paraphrases["sentence"].tolist())
    sim = cosine_matrix(emb, matcher.competency_embeddings)
    rows = []
    for i, (expected, sentence) in enumerate(zip(paraphrases["competency_id"], paraphrases["sentence"], strict=True)):
        order = np.argsort(-sim[i])
        ranked = [matcher.competency_ids[j] for j in order]
        best = matcher.reference.competency(ranked[0])
        rows.append({
            "phrase": sentence,
            "attendu": matcher.reference.competency(expected).name,
            "prédit": best.name if sim[i, order[0]] > 0 else "— (aucun mot commun)",
            "cos": round(float(sim[i, order[0]]), 3),
            "rang": ranked.index(expected) + 1,
        })
    return pd.DataFrame(rows)


def summarize_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Top-1, Top-3 et MRR ; plus le Top-1 tolérant si la colonne existe.

    MRR = moyenne de 1/rang : 1 si la bonne réponse est toujours première,
    0,5 si elle est en moyenne deuxième. C'est plus précis que le Top-k
    parce qu'on tient compte de la place exacte.
    """
    metrics = {
        "top1": float((df["rang"] == 1).mean()),
        "top3": float((df["rang"] <= 3).mean()),
        "mrr": float((1.0 / df["rang"]).mean()),
    }
    if "tolerant" in df:
        metrics["top1_tolerant"] = float(df["tolerant"].mean())
    return metrics


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """Intervalle de confiance bootstrap (percentiles) de la moyenne.

    Nos jeux sont petits (24 profils, 120 phrases) : l'intervalle rappelle
    l'incertitude d'une métrique et évite de sur-interpréter 2 points d'écart.
    """
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def mrr_ci(df: pd.DataFrame) -> tuple[float, float]:
    return bootstrap_ci(1.0 / df["rang"].to_numpy())


# =============================================================================
# Calibration par encodeur (comparaison équitable)
# =============================================================================
def calibrate_encoder(matcher: SkillMatcher, dev_profiles: list[dict]) -> tuple[float, float]:
    """Fixe (τ0, τ1) de l'encodeur avec la règle des centiles, sur le jeu de développement.

    Chaque encodeur a sa propre échelle de cosinus : sans cette étape, comparer
    SBERT, E5 ou des vecteurs de mots avec les seuils de SBERT serait injuste.
    """
    stats = calibration_statistics(matcher, dev_profiles)
    matcher.encoder.calibration = (round(stats.floor, 3), round(stats.ceiling, 3))
    return matcher.encoder.calibration


# =============================================================================
# Ablations : texte encodé pour représenter une compétence
# =============================================================================
REFERENCE_TEXT_MODES = {
    "nom": lambda c: c.name,
    "description": lambda c: c.description,
    "nom + description": lambda c: c.text,
    "nom + description + mots-clés": lambda c: f"{c.text} Mots-clés : {', '.join(c.keywords)}.",
}


def with_reference_text(matcher: SkillMatcher, mode: str) -> SkillMatcher:
    """Copie du moteur dont les compétences sont encodées avec une autre représentation."""
    text_of = REFERENCE_TEXT_MODES[mode]
    clone = copy.copy(matcher)
    clone.competency_embeddings = matcher.encoder.encode([text_of(c) for c in matcher.reference.competencies])
    return clone


# =============================================================================
# Négations
# =============================================================================
def evaluate_negations(matcher: SkillMatcher, negations: pd.DataFrame,
                       config: ScoringConfig | None = None) -> pd.DataFrame:
    """Score sémantique obtenu par la compétence visée à partir d'une phrase NÉGATIVE.

    Idéalement 0 : « Je n'ai jamais écrit de requête SQL » ne doit pas prouver SQL.
    """
    rows = []
    for cid, sentence in zip(negations["competency_id"], negations["sentence"], strict=True):
        result = matcher.analyze(UserResponses(open_answers={"q_tools": sentence}), config)
        cs = result.competency_scores[cid]
        rows.append({"phrase": sentence, "compétence": matcher.reference.competency(cid).name,
                     "cos": round(cs.semantic_raw, 3), "sémantique": round(cs.semantic, 3),
                     "preuve_créée": cs.semantic > 0})
    return pd.DataFrame(rows)


# =============================================================================
# Sensibilité des poids et justification des seuils
# =============================================================================
def sensitivity(matcher: SkillMatcher, profiles: list[dict], param: str, values: Sequence[float],
                mode: str = "complet") -> pd.DataFrame:
    """Métriques de recommandation quand un paramètre de `ScoringConfig` varie."""
    rows = []
    for value in values:
        cfg = replace(matcher.config, **{param: value})
        metrics = summarize_metrics(evaluate_profiles(matcher, profiles, mode, cfg))
        rows.append({param: value, **metrics})
    return pd.DataFrame(rows)


def competency_threshold_table(matcher: SkillMatcher, paraphrases: pd.DataFrame,
                               thresholds: Sequence[float]) -> pd.DataFrame:
    """Taux de paires (phrase, compétence) au-dessus de chaque seuil, en texte seul.

    Paire positive = la compétence que la phrase décrit ; négative = les 39 autres.
    Le score comparé est S_c = α·s_c (aucun signal déclaratif) : c'est le cas le
    plus exigeant pour le statut « partielle » / « acquise ».
    """
    floor, ceiling = matcher.encoder.calibration
    emb = matcher.encoder.encode(paraphrases["sentence"].tolist())
    sem = np.clip((cosine_matrix(emb, matcher.competency_embeddings) - floor) / (ceiling - floor), 0, 1)
    score = matcher.config.semantic_weight * sem
    target = np.array([matcher.competency_ids.index(c) for c in paraphrases["competency_id"]])
    positive = np.zeros_like(score, dtype=bool)
    positive[np.arange(len(target)), target] = True
    rows = []
    for t in thresholds:
        above = score >= t
        rows.append({"seuil": t,
                     "positives au-dessus": float(above[positive].mean()),
                     "négatives au-dessus": float(above[~positive].mean()),
                     "précision": float(above[positive].sum() / max(above.sum(), 1))})
    return pd.DataFrame(rows)


def job_score_distribution(matcher: SkillMatcher, profiles: list[dict]) -> dict[str, np.ndarray]:
    """Scores du métier attendu vs métiers non pertinents (classés 4e ou au-delà)."""
    expected, others = [], []
    for profile in profiles:
        result = matcher.analyze(profile["responses"])
        for rank, rec in enumerate(result.ranking, start=1):
            if rec.job_id == profile["expected_job"]:
                expected.append(rec.score)
            elif rank >= 4:
                others.append(rec.score)
    return {"attendu": np.array(expected), "non_pertinents": np.array(others)}


def time_per_profile(matcher: SkillMatcher, profiles: list[dict]) -> float:
    """Temps moyen d'analyse d'un profil (ms), cache d'embeddings vidé au préalable."""
    cache = getattr(matcher.encoder, "_cache", None)
    if cache is not None:
        cache.clear()
    start = time.perf_counter()
    for profile in profiles:
        matcher.analyze(profile["responses"])
    return (time.perf_counter() - start) / len(profiles) * 1000


__all__ = [
    "MODES", "REFERENCE_TEXT_MODES", "ablate", "bootstrap_ci", "calibrate_encoder", "calibration_statistics",
    "competency_threshold_table", "evaluate_negations", "evaluate_paraphrases", "evaluate_profiles",
    "job_score_distribution", "mrr_ci", "sensitivity", "summarize_metrics", "time_per_profile",
    "with_reference_text",
]
