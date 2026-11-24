"""Lecture et vérification du référentiel (blocs, compétences, métiers, outils, questions).

Le référentiel est en CSV/JSON pour pouvoir le modifier sans toucher au code.
Au chargement on vérifie qu'il est cohérent : un ID qui n'existe pas ou un bloc
vide donnerait sinon des scores faux sans aucun message d'erreur.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .config import DEMO_PROFILES_PATH, REFERENCE_DIR, TEST_PROFILES_PATH
from .schemas import (
    Block,
    Competency,
    GuidedQuestion,
    Job,
    OpenQuestion,
    Questionnaire,
    ReferenceData,
    Tool,
    UserResponses,
)

logger = logging.getLogger(__name__)

LIST_SEPARATOR = ";"


class DataValidationError(ValueError):
    """Erreur levée quand le référentiel a un problème."""


def _split(value: object) -> tuple[str, ...]:
    """Transforme une cellule "A;B;C" en tuple ("A", "B", "C"). Cellule vide = tuple vide."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ()
    return tuple(part.strip() for part in str(value).split(LIST_SEPARATOR) if part.strip())


def _read_csv(path: Path, required_columns: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Fichier de référence introuvable : {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = required_columns - set(df.columns)
    if missing:
        raise DataValidationError(f"{path.name} : colonnes manquantes {sorted(missing)}")
    # On enlève les espaces en trop au début et à la fin des cellules.
    return df.apply(lambda col: col.str.strip())


def load_reference(directory: Path = REFERENCE_DIR) -> ReferenceData:
    """Charge tous les fichiers du référentiel, les transforme en objets et les vérifie."""
    # Étape 1 : on lit les fichiers
    blocks_df = _read_csv(directory / "blocks.csv", {"block_id", "name", "description", "weight"})
    comps_df = _read_csv(directory / "competencies.csv",
                         {"competency_id", "name", "description", "block_id", "keywords"})
    jobs_df = _read_csv(directory / "jobs.csv",
                        {"job_id", "title", "description", "core_competencies", "secondary_competencies"})
    tools_df = _read_csv(directory / "tools.csv", {"tool", "competency_ids"})
    with open(directory / "questionnaire.json", encoding="utf-8") as fh:
        q_raw = json.load(fh)

    # Étape 2 : on transforme les lignes en objets Python
    blocks = tuple(
        Block(r.block_id, r.name, r.description, float(r.weight or 1.0))
        for r in blocks_df.itertuples(index=False)
    )
    competencies = tuple(
        Competency(r.competency_id, r.name, r.description, r.block_id, _split(r.keywords))
        for r in comps_df.itertuples(index=False)
    )
    jobs = tuple(
        Job(r.job_id, r.title, r.description, _split(r.core_competencies), _split(r.secondary_competencies))
        for r in jobs_df.itertuples(index=False)
    )
    tools = tuple(Tool(r.tool, _split(r.competency_ids)) for r in tools_df.itertuples(index=False))
    questionnaire = Questionnaire(
        education_levels=tuple(q_raw["education_levels"]),
        experience_levels=tuple(q_raw["experience_levels"]),
        open_questions=tuple(OpenQuestion(**q) for q in q_raw["open_questions"]),
        guided_questions=tuple(
            GuidedQuestion(q["question_id"], q["text"], tuple(q["competency_ids"]))
            for q in q_raw["guided_questions"]
        ),
    )

    reference = ReferenceData(blocks, competencies, jobs, tools, questionnaire)

    # Étape 3 : on vérifie que tout est cohérent
    validate_reference(reference)
    logger.info("Référentiel chargé : %d blocs, %d compétences, %d métiers, %d outils.",
                len(blocks), len(competencies), len(jobs), len(tools))
    return reference


def validate_reference(ref: ReferenceData) -> None:
    """Vérifie le référentiel et lève DataValidationError avec la liste de tous les problèmes trouvés."""
    errors: list[str] = []

    def check_unique(ids: list[str], label: str) -> None:
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            errors.append(f"{label} en double : {dupes}")

    block_ids = [b.block_id for b in ref.blocks]
    comp_ids = [c.competency_id for c in ref.competencies]
    check_unique(block_ids, "Blocs")
    check_unique(comp_ids, "Compétences")
    check_unique([j.job_id for j in ref.jobs], "Métiers")
    check_unique([q.question_id for q in ref.questionnaire.open_questions]
                 + [q.question_id for q in ref.questionnaire.guided_questions], "Questions")

    known_blocks, known_comps = set(block_ids), set(comp_ids)

    for c in ref.competencies:
        if c.block_id not in known_blocks:
            errors.append(f"Compétence {c.competency_id} : bloc inconnu {c.block_id}")
        if len(c.description.split()) < 5:
            errors.append(f"Compétence {c.competency_id} : description trop courte pour l'analyse sémantique")
    for b in ref.blocks:
        if not ref.competencies_of_block(b.block_id):
            errors.append(f"Bloc {b.block_id} sans compétence")
        if b.weight <= 0:
            errors.append(f"Bloc {b.block_id} : poids non positif")
    for j in ref.jobs:
        if not j.core_competencies:
            errors.append(f"Métier {j.job_id} sans compétence cœur")
        unknown = set(j.required_competencies) - known_comps
        if unknown:
            errors.append(f"Métier {j.job_id} : compétences inconnues {sorted(unknown)}")
        overlap = set(j.core_competencies) & set(j.secondary_competencies)
        if overlap:
            errors.append(f"Métier {j.job_id} : compétences à la fois cœur et complémentaires {sorted(overlap)}")
    for t in ref.tools:
        unknown = set(t.competency_ids) - known_comps
        if unknown or not t.competency_ids:
            errors.append(f"Outil {t.name} : compétences invalides {sorted(unknown)}")
    for g in ref.questionnaire.guided_questions:
        unknown = set(g.competency_ids) - known_comps
        if unknown:
            errors.append(f"Question {g.question_id} : compétences inconnues {sorted(unknown)}")
    if not any(q.purpose == "skills" for q in ref.questionnaire.open_questions):
        errors.append("Le questionnaire doit contenir au moins une question ouverte de compétences")

    if errors:
        raise DataValidationError("Référentiel invalide :\n- " + "\n- ".join(errors))


def load_demo_profiles(path: Path = DEMO_PROFILES_PATH) -> list[dict]:
    """Charge des profils annotés (démo ou test).

    Pour chaque profil : le nom, le métier attendu, les autres métiers qu'on juge
    défendables (acceptable_jobs, pour le Top-1 "tolérant") et les réponses.
    """
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return [
        {"label": p["label"], "expected_job": p.get("expected_job"),
         "acceptable_jobs": list(p.get("acceptable_jobs", [])),
         "responses": UserResponses.from_dict(p["responses"])}
        for p in raw
    ]


def load_test_profiles(path: Path = TEST_PROFILES_PATH) -> list[dict]:
    """Profils de **test** : jamais utilisés pour régler les seuils ou la calibration."""
    return load_demo_profiles(path)
