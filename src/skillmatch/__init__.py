"""SkillMatch : on analyse les compétences d'une personne et on lui recommande des métiers."""

from .config import ScoringConfig
from .data_loader import DataValidationError, load_demo_profiles, load_reference, load_test_profiles
from .encoders import FastTextEncoder, SentenceTransformerEncoder, TextEncoder, TfidfEncoder
from .matcher import SkillMatcher
from .schemas import AnalysisResult, ReferenceData, UserResponses


def build_tfidf_encoder(reference: ReferenceData) -> TfidfEncoder:
    """Crée l'encodeur TF-IDF (comparaison par mots-clés) à partir des textes du référentiel."""
    corpus = [c.text for c in reference.competencies] + [j.text for j in reference.jobs]
    return TfidfEncoder(corpus)


def reference_corpus(reference: ReferenceData) -> list[str]:
    """Tous les textes du référentiel (compétences + métiers). Sert à calculer l'IDF."""
    return [c.text for c in reference.competencies] + [j.text for j in reference.jobs]


def build_fasttext_encoder(reference: ReferenceData) -> FastTextEncoder:
    """Crée l'encodeur fastText, avec l'IDF calculé sur le référentiel."""
    return FastTextEncoder.from_files(reference_corpus(reference))


__all__ = [
    "AnalysisResult",
    "DataValidationError",
    "FastTextEncoder",
    "ReferenceData",
    "ScoringConfig",
    "SentenceTransformerEncoder",
    "SkillMatcher",
    "TextEncoder",
    "TfidfEncoder",
    "UserResponses",
    "build_fasttext_encoder",
    "build_tfidf_encoder",
    "load_demo_profiles",
    "load_test_profiles",
    "load_reference",
    "reference_corpus",
]
