import shutil

import pytest

from skillmatch.data_loader import DataValidationError, load_reference


def test_reference_sizes(reference):
    assert len(reference.blocks) == 8
    assert len(reference.competencies) == 40
    assert len(reference.jobs) == 12


def test_every_block_has_competencies(reference):
    for block in reference.blocks:
        assert reference.competencies_of_block(block.block_id)


def test_jobs_reference_known_competencies(reference):
    known = {c.competency_id for c in reference.competencies}
    for job in reference.jobs:
        assert set(job.required_competencies) <= known


def test_questionnaire_has_open_skill_and_interest_questions(reference):
    purposes = {q.purpose for q in reference.questionnaire.open_questions}
    assert purposes == {"skills", "interests"}


def test_invalid_reference_is_rejected(tmp_path):
    # On copie le référentiel et on le casse exprès : un métier pointe vers une compétence qui n'existe pas.
    src = load_reference.__defaults__[0]
    for f in src.iterdir():
        shutil.copy(f, tmp_path / f.name)
    jobs = tmp_path / "jobs.csv"
    jobs.write_text(jobs.read_text(encoding="utf-8").replace("C01;C02;C03;C05", "C01;C99"), encoding="utf-8")
    with pytest.raises(DataValidationError, match="C99"):
        load_reference(tmp_path)
