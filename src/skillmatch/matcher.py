"""Le moteur principal : il prend les réponses et sort les recommandations.

SkillMatcher enchaîne toutes les étapes :

    réponses -> 1. on découpe les réponses en phrases (les "preuves") et on écarte
                   les négations et les simples intentions (règles de polarité)
             -> 2. on transforme les phrases en vecteurs (embeddings)
             -> 3. on calcule le cosinus entre chaque phrase et chaque compétence
             -> 4. on calcule le score de chaque compétence (texte + déclaratif)
             -> 5. on calcule la couverture par bloc et la couverture globale
             -> 6. on calcule le score de chaque métier (couverture + envies)
             -> 7. on trie, on garde le top 3 et on génère les explications

Les vecteurs du référentiel sont calculés une seule fois, à la création.
"""

from __future__ import annotations

import logging

import numpy as np

from .config import ScoringConfig
from .encoders import TextEncoder, cosine_matrix
from .explanations import explain_job, select_gaps, select_strengths, summarize_profile
from .preprocessing import normalize_text, sentence_polarity, split_on_contrast, split_sentences
from .schemas import (
    AnalysisResult,
    CompetencyScore,
    DiscardedSentence,
    EvidenceSentence,
    JobRecommendation,
    ReferenceData,
    UserResponses,
)
from .scoring import (
    calibrate,
    competency_score,
    competency_status,
    declared_signal,
    job_score,
    match_level,
    weighted_coverage,
)

logger = logging.getLogger(__name__)


class SkillMatcher:
    """Compare le profil d'une personne au référentiel et classe les métiers."""

    def __init__(self, reference: ReferenceData, encoder: TextEncoder,
                 config: ScoringConfig | None = None) -> None:
        self.reference = reference
        self.encoder = encoder
        self.config = config or ScoringConfig()

        # On fixe l'ordre des compétences et des métiers : c'est l'ordre des colonnes des matrices.
        self.competency_ids: list[str] = [c.competency_id for c in reference.competencies]
        self.job_ids: list[str] = [j.job_id for j in reference.jobs]

        # On encode le référentiel une bonne fois pour toutes (ça évite de le refaire à chaque analyse).
        self.competency_embeddings: np.ndarray = encoder.encode([c.text for c in reference.competencies])
        self.job_embeddings: np.ndarray = encoder.encode([j.text for j in reference.jobs])

        # On sépare les questions qui prouvent des compétences et celles qui parlent des envies.
        oq = reference.questionnaire.open_questions
        self.skill_question_ids = {q.question_id for q in oq if q.purpose == "skills"}
        self.interest_question_ids = {q.question_id for q in oq if q.purpose == "interests"}

        # Pour savoir quelles compétences sont liées à chaque outil et à chaque question oui/non.
        self._tool_map = {t.name: t.competency_ids for t in reference.tools}
        self._guided_map = {g.question_id: g.competency_ids for g in reference.questionnaire.guided_questions}

    # Étape 1 : les phrases-preuves
    def _units(self, text: str, cfg: ScoringConfig) -> list[str]:
        """Les unités de preuve d'une réponse : ses phrases (par défaut) ou la réponse entière (ablation)."""
        if cfg.segment_sentences:
            return split_sentences(text)
        whole = normalize_text(text).replace("\n", " ").strip()
        return [whole] if len(whole.split()) >= 2 else []

    def split_evidence(self, responses: UserResponses, config: ScoringConfig | None = None
                       ) -> tuple[list[EvidenceSentence], list[DiscardedSentence]]:
        """Découpe les réponses "compétences" en phrases-preuves et en phrases écartées.

        1. on découpe en phrases (une phrase = une preuve à part) ;
        2. on coupe aux mots de contraste ("..., mais je n'ai jamais ...") ;
        3. règles de polarité : les phrases négatives sont écartées, les intentions
           ("j'aimerais apprendre...") sont gardées de côté pour les envies ;
        4. on enlève les doublons (sans tenir compte des majuscules).
        """
        cfg = config or self.config
        seen: set[str] = set()
        evidence: list[EvidenceSentence] = []
        discarded: list[DiscardedSentence] = []
        for question in self.reference.questionnaire.open_questions:
            if question.question_id not in self.skill_question_ids:
                continue
            for sentence in self._units(responses.open_answers.get(question.question_id, ""), cfg):
                units = split_on_contrast(sentence) if cfg.filter_polarity else [sentence]
                for unit in units:
                    key = unit.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    polarity = sentence_polarity(unit) if cfg.filter_polarity else "affirmation"
                    if polarity == "affirmation":
                        evidence.append(EvidenceSentence(unit, question.question_id))
                    else:
                        discarded.append(DiscardedSentence(unit, question.question_id, polarity))
        return evidence, discarded

    def extract_evidence(self, responses: UserResponses, config: ScoringConfig | None = None
                         ) -> list[EvidenceSentence]:
        """Seulement les phrases-preuves (sert pour la calibration et le notebook)."""
        return self.split_evidence(responses, config)[0]

    def build_interest_text(self, responses: UserResponses,
                            intentions: list[DiscardedSentence] | None = None) -> str:
        """Construit le texte des envies : la réponse libre, les intentions repérées et les domaines cochés."""
        parts = [responses.open_answers.get(qid, "").strip() for qid in sorted(self.interest_question_ids)]
        parts += [d.text.rstrip(".") + "." for d in (intentions or []) if d.reason == "intention"]
        if responses.interest_blocks:
            names = ", ".join(self.reference.block(b).name for b in responses.interest_blocks
                              if b in {blk.block_id for blk in self.reference.blocks})
            parts.append(f"Domaines qui m'intéressent : {names}.")
        return " ".join(p for p in parts if p)

    # Étape 4 : les indices déclaratifs
    def _explicit_competencies(self, responses: UserResponses) -> set[str]:
        """Compétences que la personne indique directement (outil coché ou "oui" à une question)."""
        explicit: set[str] = set()
        for tool in responses.tools:
            explicit.update(self._tool_map.get(tool, ()))
        for qid, answer in responses.guided.items():
            if answer:
                explicit.update(self._guided_map.get(qid, ()))
        return explicit

    # Toute l'analyse, étape par étape
    def analyze(self, responses: UserResponses, config: ScoringConfig | None = None) -> AnalysisResult:
        """Fait toute l'analyse d'un questionnaire.

        Args:
            responses: les réponses de la personne.
            config: pour changer les réglages juste pour cette analyse (par
                exemple avec les curseurs de l'appli). Pas besoin de réencoder.
        """
        cfg = config or self.config
        # Bornes de calibration propres à l'encodeur ; (0, 1) = cosinus brut (ablation).
        floor, ceiling = self.encoder.calibration if cfg.use_calibration else (0.0, 1.0)

        # 1. On récupère les phrases-preuves (et les phrases écartées par les règles de polarité)
        evidence, discarded = self.split_evidence(responses, cfg)

        # 2-3. On encode les phrases et on calcule le cosinus avec chaque compétence
        evidence_emb = self.encoder.encode([e.text for e in evidence])
        sim = cosine_matrix(evidence_emb, self.competency_embeddings)  # (n_phrases, n_compétences)

        if evidence:
            # (1) Pour chaque compétence on garde la phrase qui colle le mieux (max) :
            #     une seule bonne phrase suffit à prouver une compétence.
            #     "mean" (moyenne, comme le pseudo-code du sujet) ne sert qu'à l'ablation.
            raw = sim.max(axis=0) if cfg.aggregation == "max" else sim.mean(axis=0)
            best_idx = sim.argmax(axis=0)    # et laquelle c'est (pour l'explication)
        else:
            raw = np.zeros(len(self.competency_ids))
            best_idx = np.zeros(len(self.competency_ids), dtype=int)
        semantic = calibrate(raw, floor, ceiling)  # (2)

        # 4. Score de chaque compétence
        explicit = self._explicit_competencies(responses)
        scores: dict[str, CompetencyScore] = {}
        for j, comp in enumerate(self.reference.competencies):
            cid = comp.competency_id
            declared = declared_signal(cid in explicit, responses.likert.get(comp.block_id), cfg)  # (3)
            s = competency_score(float(semantic[j]), declared, cfg)                              # (4)
            scores[cid] = CompetencyScore(
                competency_id=cid,
                semantic_raw=float(raw[j]),
                semantic=float(semantic[j]),
                declared=declared,
                score=s,
                evidence=evidence[int(best_idx[j])] if evidence else None,
                status=competency_status(s, cfg),
            )
        flat_scores = {cid: cs.score for cid, cs in scores.items()}

        # 5. Couverture de chaque bloc, puis couverture globale (formule du sujet)
        block_coverage = {
            b.block_id: float(np.mean([flat_scores[c.competency_id]
                                       for c in self.reference.competencies_of_block(b.block_id)]))
            for b in self.reference.blocks
        }
        global_coverage = weighted_coverage(block_coverage, {b.block_id: b.weight for b in self.reference.blocks})

        # 6. Affinité : on compare les envies de la personne (et ses intentions) à la description de chaque métier
        interest_text = self.build_interest_text(responses, discarded)
        if interest_text:
            interest_emb = self.encoder.encode([interest_text])
            interest_raw = cosine_matrix(interest_emb, self.job_embeddings)[0]
            interests: dict[str, float | None] = {
                jid: float(v) for jid, v in zip(self.job_ids, calibrate(interest_raw, floor, ceiling), strict=True)
            }
        else:
            interests = {jid: None for jid in self.job_ids}

        # 6-7. Score de chaque métier, explications, puis classement
        ranking: list[JobRecommendation] = []
        for job in self.reference.jobs:
            weights = {c: cfg.core_weight for c in job.core_competencies}
            weights.update({c: cfg.secondary_weight for c in job.secondary_competencies})
            coverage = weighted_coverage(flat_scores, weights)
            total_w = sum(weights.values())
            contributions = {c: w * flat_scores[c] / total_w for c, w in weights.items()}
            final = job_score(coverage, interests[job.job_id], cfg)
            level = match_level(final, cfg)
            strengths = select_strengths(job, scores, contributions, cfg)
            gaps = select_gaps(job, scores, cfg)
            ranking.append(JobRecommendation(
                job_id=job.job_id,
                title=job.title,
                score=final,
                coverage=coverage,
                interest=interests[job.job_id],
                level=level,
                strengths=tuple(strengths),
                gaps=tuple(gaps),
                explanation=explain_job(job, self.reference, scores, strengths, gaps, coverage,
                                        interests[job.job_id], final, level, cfg),
                contributions=contributions,
            ))
        ranking.sort(key=lambda r: r.score, reverse=True)

        summary = summarize_profile(self.reference, block_coverage, global_coverage, scores,
                                    len(evidence), responses.experience,
                                    ranking[0].title if ranking else None, len(discarded))

        logger.debug("Analyse terminée : %d phrases, top=%s", len(evidence), ranking[0].job_id)
        return AnalysisResult(
            encoder_name=self.encoder.name,
            config=cfg.to_dict(),
            evidence=evidence,
            competency_scores=scores,
            block_coverage=block_coverage,
            global_coverage=global_coverage,
            ranking=ranking,
            profile_summary=summary,
            similarity_matrix=sim,
            evidence_embeddings=evidence_emb,
            discarded=discarded,
            interest_text=interest_text,
        )
