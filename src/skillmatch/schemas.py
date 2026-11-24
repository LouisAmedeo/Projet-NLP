"""Les structures de données du projet : référentiel, réponses et résultats.

On utilise des dataclasses pour savoir exactement ce qui circule entre les
modules, et pour pouvoir tout sauvegarder facilement en JSON.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

# Référentiel


@dataclass(frozen=True)
class Block:
    """Un bloc de compétences, par exemple "Machine Learning"."""

    block_id: str
    name: str
    description: str
    weight: float = 1.0


@dataclass(frozen=True)
class Competency:
    """Une compétence, avec une description en phrases normales."""

    competency_id: str
    name: str
    description: str
    block_id: str
    keywords: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        """Le texte qu'on donne au modèle : nom + description, pour qu'il ait du contexte."""
        return f"{self.name}. {self.description}"


@dataclass(frozen=True)
class Job:
    """Un métier, avec ses compétences principales et secondaires."""

    job_id: str
    title: str
    description: str
    core_competencies: tuple[str, ...]
    secondary_competencies: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return f"{self.title}. {self.description}"

    @property
    def required_competencies(self) -> tuple[str, ...]:
        return self.core_competencies + self.secondary_competencies

    def is_core(self, competency_id: str) -> bool:
        return competency_id in self.core_competencies


@dataclass(frozen=True)
class Tool:
    """Un outil qu'on peut cocher (Python, SQL...) et les compétences qu'il montre."""

    name: str
    competency_ids: tuple[str, ...]


@dataclass(frozen=True)
class OpenQuestion:
    """Une question ouverte. purpose dit si elle parle des compétences ("skills") ou des envies ("interests")."""

    question_id: str
    text: str
    help: str = ""
    purpose: Literal["skills", "interests"] = "skills"


@dataclass(frozen=True)
class GuidedQuestion:
    """Une question oui/non liée à une ou plusieurs compétences."""

    question_id: str
    text: str
    competency_ids: tuple[str, ...]


@dataclass(frozen=True)
class Questionnaire:
    education_levels: tuple[str, ...]
    experience_levels: tuple[str, ...]
    open_questions: tuple[OpenQuestion, ...]
    guided_questions: tuple[GuidedQuestion, ...]


@dataclass(frozen=True)
class ReferenceData:
    """Tout le référentiel, avec des dictionnaires pour retrouver vite un élément par son ID."""

    blocks: tuple[Block, ...]
    competencies: tuple[Competency, ...]
    jobs: tuple[Job, ...]
    tools: tuple[Tool, ...]
    questionnaire: Questionnaire

    # Dictionnaires remplis juste après la création (on ne les affiche pas).
    _block_index: dict[str, Block] = field(init=False, repr=False, compare=False)
    _competency_index: dict[str, Competency] = field(init=False, repr=False, compare=False)
    _job_index: dict[str, Job] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_block_index", {b.block_id: b for b in self.blocks})
        object.__setattr__(self, "_competency_index", {c.competency_id: c for c in self.competencies})
        object.__setattr__(self, "_job_index", {j.job_id: j for j in self.jobs})

    def block(self, block_id: str) -> Block:
        return self._block_index[block_id]

    def competency(self, competency_id: str) -> Competency:
        return self._competency_index[competency_id]

    def job(self, job_id: str) -> Job:
        return self._job_index[job_id]

    def competencies_of_block(self, block_id: str) -> list[Competency]:
        return [c for c in self.competencies if c.block_id == block_id]


# Réponses utilisateur


@dataclass
class UserResponses:
    """Les réponses d'une personne au questionnaire (sauvegardées telles quelles en JSON)."""

    respondent: str | None = None
    education: str | None = None
    experience: str | None = None
    interest_blocks: list[str] = field(default_factory=list)
    likert: dict[str, int] = field(default_factory=dict)        # block_id -> 1..5
    guided: dict[str, bool] = field(default_factory=dict)       # question_id -> oui/non
    tools: list[str] = field(default_factory=list)              # noms d'outils cochés
    open_answers: dict[str, str] = field(default_factory=dict)  # question_id -> texte libre

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserResponses:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def word_count(self, question_ids: set[str] | None = None) -> int:
        """Compte les mots des réponses ouvertes (on peut choisir quelles questions)."""
        return sum(
            len(text.split())
            for qid, text in self.open_answers.items()
            if question_ids is None or qid in question_ids
        )


# Résultats d'analyse


@dataclass(frozen=True)
class EvidenceSentence:
    """Une phrase tirée d'une réponse ouverte. C'est une "preuve" qu'on compare aux compétences."""

    text: str
    question_id: str


@dataclass(frozen=True)
class DiscardedSentence:
    """Phrase écartée des preuves de compétence, avec la règle qui l'a écartée.

    * ``négation`` : « Je n'ai jamais utilisé Spark » ne prouve pas la compétence Spark ;
    * ``intention`` : « J'aimerais apprendre Docker » est reversée dans les aspirations.
    """

    text: str
    question_id: str
    reason: Literal["négation", "intention"]


@dataclass(frozen=True)
class CompetencyScore:
    competency_id: str
    semantic_raw: float          # meilleur cosinus brut (r_c)
    semantic: float              # cosinus recalé entre 0 et 1 (s_c)
    declared: float              # partie déclarative entre 0 et 1 (d_c)
    score: float                 # score final : alpha*s_c + (1-alpha)*d_c
    evidence: EvidenceSentence | None  # la phrase qui colle le mieux (si la personne a écrit du texte)
    status: Literal["acquise", "partielle", "à développer"]


@dataclass(frozen=True)
class JobRecommendation:
    job_id: str
    title: str
    score: float
    coverage: float
    interest: float | None
    level: str
    strengths: tuple[str, ...]   # competency_ids
    gaps: tuple[str, ...]        # competency_ids des compétences principales qui manquent
    explanation: str
    contributions: dict[str, float]  # competency_id -> poids * score (ce que chaque compétence apporte)


@dataclass
class AnalysisResult:
    """Tout le résultat d'une analyse. Utilisé par l'appli, le notebook et la sauvegarde."""

    encoder_name: str
    config: dict[str, Any]
    evidence: list[EvidenceSentence]
    competency_scores: dict[str, CompetencyScore]
    block_coverage: dict[str, float]
    global_coverage: float
    ranking: list[JobRecommendation]  # tous les métiers, triés
    profile_summary: str
    # Matrices gardées pour les graphiques (pas sauvegardées en JSON).
    similarity_matrix: np.ndarray = field(repr=False)   # (n_phrases, n_compétences)
    evidence_embeddings: np.ndarray = field(repr=False)  # (n_phrases, dim)
    # Phrases écartées par les règles de polarité (affichées pour la transparence).
    discarded: list[DiscardedSentence] = field(default_factory=list)
    # Texte d'aspirations réellement comparé aux métiers (affinité d'intérêt).
    interest_text: str = ""

    @property
    def top_recommendations(self) -> list[JobRecommendation]:
        return self.ranking[: int(self.config.get("top_k", 3))]

    def to_dict(self) -> dict[str, Any]:
        """Version du résultat qu'on peut mettre en JSON (sans les matrices numpy)."""
        return {
            "encoder_name": self.encoder_name,
            "config": self.config,
            "global_coverage": round(self.global_coverage, 4),
            "block_coverage": {k: round(v, 4) for k, v in self.block_coverage.items()},
            "profile_summary": self.profile_summary,
            "top_recommendations": [asdict(r) for r in self.top_recommendations],
            "ranking": [{"job_id": r.job_id, "title": r.title, "score": round(r.score, 4)}
                        for r in self.ranking],
            "competency_scores": {k: asdict(v) for k, v in self.competency_scores.items()},
            "evidence": [asdict(e) for e in self.evidence],
            "discarded": [asdict(d) for d in self.discarded],
            "interest_text": self.interest_text,
        }
