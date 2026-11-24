"""Les formules du scoring, sous forme de petites fonctions simples à tester.

Rappel des formules (détails dans docs/ANALYSE_EXIGENCES.md §5) :

(2) s_c   = clip((r_c - tau0) / (tau1 - tau0), 0, 1)   on recale le cosinus
(3) d_c   = lambda*x_c + (1-lambda)*(L_b - 1)/4        partie déclarative
(4) S_c   = alpha*s_c + (1-alpha)*d_c                  score d'une compétence
(5) Cov   = somme(W_i*S_i) / somme(W_i)                couverture pondérée
(6) Score = beta*Cov_j + (1-beta)*A_j                  score d'un métier
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .config import ScoringConfig

LIKERT_MIN, LIKERT_MAX = 1, 5


def calibrate(raw: np.ndarray | float, floor: float, ceiling: float) -> np.ndarray | float:
    """(2) Recale un cosinus brut entre 0 et 1 en enlevant le bruit de fond.

    Avec SBERT, deux phrases qui n'ont rien à voir ont souvent un cosinus
    autour de 0,2. Ça ne veut pas dire qu'elles se ressemblent un peu.
    Donc : sous floor on met 0, au-dessus de ceiling on met 1, et entre les
    deux on fait une règle de trois.
    """
    if ceiling <= floor:
        raise ValueError("ceiling doit être strictement supérieur à floor.")
    return np.clip((np.asarray(raw, dtype=float) - floor) / (ceiling - floor), 0.0, 1.0)


def likert_to_unit(value: int | None) -> float:
    """Transforme une note de 1 à 5 en valeur entre 0 et 1. Pas de réponse = 0."""
    if value is None:
        return 0.0
    value = min(max(int(value), LIKERT_MIN), LIKERT_MAX)
    return (value - LIKERT_MIN) / (LIKERT_MAX - LIKERT_MIN)


def declared_signal(explicit: bool, likert: int | None, config: ScoringConfig) -> float:
    """(3) Ce que la personne déclare : outil coché ou "oui" à une question, plus sa note Likert."""
    lam = config.explicit_weight
    return lam * float(explicit) + (1.0 - lam) * likert_to_unit(likert)


def competency_score(semantic: float, declared: float, config: ScoringConfig) -> float:
    """(4) Score d'une compétence. Le texte libre compte plus que le déclaratif (alpha = 0,7)."""
    alpha = config.semantic_weight
    return alpha * semantic + (1.0 - alpha) * declared


def weighted_coverage(scores: Mapping[str, float], weights: Mapping[str, float]) -> float:
    """(5) Moyenne pondérée des scores, c'est la formule donnée dans le sujet.

    On ne regarde que les clés de weights. Si une clé manque dans scores,
    on compte 0 (la compétence n'a pas été montrée).
    """
    total_weight = sum(weights.values())
    if total_weight <= 0:
        return 0.0
    return sum(w * scores.get(key, 0.0) for key, w in weights.items()) / total_weight


def job_score(coverage: float, interest: float | None, config: ScoringConfig) -> float:
    """(6) Mélange couverture et affinité. Si la personne n'a rien dit sur ses envies, on garde juste la couverture."""
    if interest is None:
        return coverage
    beta = config.coverage_weight
    return beta * coverage + (1.0 - beta) * interest


def competency_status(score: float, config: ScoringConfig) -> str:
    # Transforme le score en étiquette lisible pour l'affichage.
    if score >= config.acquired_threshold:
        return "acquise"
    if score >= config.partial_threshold:
        return "partielle"
    return "à développer"


def match_level(score: float, config: ScoringConfig) -> str:
    # Même idée mais pour le score d'un métier.
    if score >= config.strong_match:
        return "Adéquation forte"
    if score >= config.partial_match:
        return "Adéquation partielle"
    return "Adéquation faible"
