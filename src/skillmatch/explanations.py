"""Génère les explications des recommandations avec des règles et des phrases toutes faites.

Pas d'IA générative ici : chaque phrase affichée vient directement d'un chiffre
de l'analyse (un score, une phrase-preuve, un seuil). Comme ça on peut tout expliquer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .config import ScoringConfig
from .schemas import Block, CompetencyScore, Job, ReferenceData

_MAX_QUOTE_WORDS = 22


def _quote(text: str, max_words: int = _MAX_QUOTE_WORDS) -> str:
    """Coupe une citation trop longue pour l'affichage."""
    words = text.split()
    return " ".join(words[:max_words]) + (" …" if len(words) > max_words else "")


def select_strengths(job: Job, scores: Mapping[str, CompetencyScore],
                     contributions: Mapping[str, float], config: ScoringConfig) -> list[str]:
    """Les compétences du métier qui rapportent le plus de points (au moins "partielles")."""
    candidates = [c for c in job.required_competencies
                  if scores[c].score >= config.partial_threshold]
    candidates.sort(key=lambda c: contributions[c], reverse=True)
    return candidates[: config.max_strengths]


def select_gaps(job: Job, scores: Mapping[str, CompetencyScore], config: ScoringConfig) -> list[str]:
    """Les compétences principales du métier qui manquent, de la plus faible à la moins faible."""
    gaps = [c for c in job.core_competencies if scores[c].score < config.partial_threshold]
    return sorted(gaps, key=lambda c: scores[c].score)


def explain_job(
    job: Job,
    reference: ReferenceData,
    scores: Mapping[str, CompetencyScore],
    strengths: Sequence[str],
    gaps: Sequence[str],
    coverage: float,
    interest: float | None,
    final_score: float,
    level: str,
    config: ScoringConfig,
) -> str:
    """Écrit l'explication (en Markdown) d'une recommandation."""
    lines: list[str] = [
        f"**{level}** avec le métier *{job.title}* (score {final_score:.0%})."
    ]

    # On montre le calcul du score
    if interest is None:
        lines.append(f"Le score correspond à la couverture pondérée des compétences requises ({coverage:.0%}).")
    else:
        lines.append(
            f"Score = {config.coverage_weight:.0%} × couverture des compétences ({coverage:.0%}) "
            f"+ {1 - config.coverage_weight:.0%} × affinité avec vos aspirations ({interest:.0%})."
        )

    # Points forts, avec la phrase de la personne comme preuve
    if strengths:
        lines.append("**Points forts identifiés :**")
        for cid in strengths:
            cs = scores[cid]
            name = reference.competency(cid).name
            tag = "compétence cœur" if job.is_core(cid) else "compétence complémentaire"
            if cs.evidence is not None and cs.semantic >= 0.5:
                lines.append(
                    f"- *{name}* ({tag}, {cs.score:.0%}) — votre réponse "
                    f"« {_quote(cs.evidence.text)} » est sémantiquement proche de cette compétence "
                    f"(similarité cosinus {cs.semantic_raw:.2f})."
                )
            else:
                lines.append(f"- *{name}* ({tag}, {cs.score:.0%}) — principalement appuyée par vos "
                             "réponses déclaratives.")
    else:
        lines.append("Aucune compétence requise n'est encore suffisamment démontrée par vos réponses.")

    # Ce qu'il faudrait travailler
    if gaps:
        names = ", ".join(f"*{reference.competency(c).name}*" for c in gaps)
        lines.append(f"**Axes de progression** (compétences cœur peu présentes dans vos réponses) : {names}.")

    # Est-ce que le poste correspond à ses envies ?
    if interest is not None:
        if interest >= 0.6:
            lines.append("Vos aspirations professionnelles sont **très alignées** avec la description de ce poste.")
        elif interest >= 0.3:
            lines.append("Vos aspirations sont **en partie alignées** avec la description de ce poste.")
        else:
            lines.append("Vos aspirations semblent **éloignées** de ce poste : vérifiez qu'il vous attire.")
    return "\n".join(lines)


def summarize_profile(
    reference: ReferenceData,
    block_coverage: Mapping[str, float],
    global_coverage: float,
    scores: Mapping[str, CompetencyScore],
    n_sentences: int,
    experience: str | None,
    top_job_title: str | None,
    n_discarded: int = 0,
) -> str:
    """Petit résumé du profil, fait avec des règles simples."""
    ranked_blocks: list[Block] = sorted(reference.blocks, key=lambda b: block_coverage[b.block_id], reverse=True)
    dominant = [b.name for b in ranked_blocks[:2]]
    weakest = ranked_blocks[-1].name
    acquired = sum(1 for s in scores.values() if s.status == "acquise")
    partial = sum(1 for s in scores.values() if s.status == "partielle")

    discarded_note = (f" ({n_discarded} autre(s) écartée(s) : négation ou simple intention)"
                      if n_discarded else "")
    parts = [
        f"Analyse de **{n_sentences} phrase(s)** issues de vos réponses libres{discarded_note}.",
        f"Votre profil est dominé par les blocs **{dominant[0]}** et **{dominant[1]}** ; "
        f"le bloc le moins couvert est *{weakest}*.",
        f"Couverture globale des compétences : **{global_coverage:.0%}** "
        f"({acquired} compétence(s) acquise(s), {partial} partielle(s) sur {len(scores)}).",
    ]
    if experience:
        parts.append(f"Expérience déclarée : {experience.lower()}.")
    if top_job_title:
        parts.append(f"Métier le plus adapté : **{top_job_title}**.")
    return " ".join(parts)
