import pytest

from skillmatch.config import ScoringConfig
from skillmatch.scoring import (
    calibrate,
    competency_score,
    competency_status,
    declared_signal,
    job_score,
    likert_to_unit,
    match_level,
    weighted_coverage,
)

CFG = ScoringConfig()


def test_weighted_coverage_matches_subject_example():
    # Exemple du sujet : (0.85 + 0.78 + 0.40) / 3 = 0.6767 ≈ 0.68
    scores = {"DA": 0.85, "ML": 0.78, "NLP": 0.40}
    assert weighted_coverage(scores, {"DA": 1, "ML": 1, "NLP": 1}) == pytest.approx(0.6767, abs=1e-4)


def test_weighted_coverage_respects_weights_and_missing_keys():
    assert weighted_coverage({"a": 1.0}, {"a": 2, "b": 1}) == pytest.approx(2 / 3)
    assert weighted_coverage({}, {}) == 0.0


@pytest.mark.parametrize("raw, expected", [(0.1, 0.0), (0.33, 0.0), (0.465, 0.5), (0.6, 1.0), (0.9, 1.0)])
def test_calibrate_is_clipped_linear(raw, expected):
    assert float(calibrate(raw, 0.33, 0.60)) == pytest.approx(expected, abs=1e-6)


def test_calibrate_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        calibrate(0.5, 0.6, 0.6)


def test_likert_conversion():
    assert likert_to_unit(1) == 0.0
    assert likert_to_unit(5) == 1.0
    assert likert_to_unit(3) == 0.5
    assert likert_to_unit(None) == 0.0
    assert likert_to_unit(9) == 1.0  # borné


def test_declared_signal_mixes_explicit_and_likert():
    assert declared_signal(True, 5, CFG) == pytest.approx(1.0)
    assert declared_signal(False, 3, CFG) == pytest.approx(0.25)
    assert declared_signal(True, None, CFG) == pytest.approx(0.5)


def test_semantic_dominates_declared():
    # Une preuve parfaite dans le texte doit compter plus qu'un 5/5 au Likert.
    assert competency_score(1.0, 0.0, CFG) > competency_score(0.0, 1.0, CFG)


def test_job_score_without_interest_is_coverage():
    assert job_score(0.7, None, CFG) == 0.7
    assert job_score(0.5, 1.0, CFG) == pytest.approx(0.8 * 0.5 + 0.2 * 1.0)


def test_status_and_levels():
    assert competency_status(0.7, CFG) == "acquise"
    assert competency_status(0.4, CFG) == "partielle"
    assert competency_status(0.1, CFG) == "à développer"
    assert match_level(0.7, CFG) == "Adéquation forte"
    assert match_level(0.45, CFG) == "Adéquation partielle"
    assert match_level(0.2, CFG) == "Adéquation faible"


@pytest.mark.parametrize("kwargs", [{"semantic_weight": 1.5}, {"core_weight": 0},
                                    {"partial_threshold": 0.9}, {"top_k": 0}, {"aggregation": "median"}])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        ScoringConfig(**kwargs)
