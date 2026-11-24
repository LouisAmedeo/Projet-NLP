"""Tests des fonctions d'évaluation (métriques, intervalles de confiance, ablations, calibration).

Tout tourne avec l'encodeur TF-IDF : rapide, déterministe, rien à télécharger.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skillmatch import SkillMatcher, UserResponses, build_tfidf_encoder, load_test_profiles
from skillmatch.config import EVAL_DIR
from skillmatch.evaluation import (
    ablate,
    bootstrap_ci,
    calibrate_encoder,
    calibration_statistics,
    evaluate_negations,
    evaluate_paraphrases,
    evaluate_profiles,
    summarize_metrics,
    with_reference_text,
)

# --- Métriques ---------------------------------------------------------------


def test_summarize_metrics_on_known_ranks():
    df = pd.DataFrame({"rang": [1, 2, 4, 1], "tolerant": [True, True, False, True]})
    metrics = summarize_metrics(df)
    assert metrics["top1"] == pytest.approx(0.5)
    assert metrics["top3"] == pytest.approx(0.75)
    assert metrics["mrr"] == pytest.approx((1 + 0.5 + 0.25 + 1) / 4)
    assert metrics["top1_tolerant"] == pytest.approx(0.75)


def test_summarize_metrics_without_tolerant_column():
    assert "top1_tolerant" not in summarize_metrics(pd.DataFrame({"rang": [1, 3]}))


def test_bootstrap_ci_contains_the_mean_and_is_reproducible():
    values = [1.0, 0.5, 0.25, 1.0, 0.33, 1.0, 0.5, 0.2]
    lo, hi = bootstrap_ci(values, n_boot=500, seed=1)
    assert lo <= np.mean(values) <= hi
    assert (lo, hi) == bootstrap_ci(values, n_boot=500, seed=1)  # même graine, même intervalle


def test_bootstrap_ci_of_constant_values_is_a_point():
    lo, hi = bootstrap_ci([0.7] * 10, n_boot=200)
    assert lo == pytest.approx(0.7) and hi == pytest.approx(0.7)


# --- Ablations ---------------------------------------------------------------


@pytest.fixture()
def full_responses():
    return UserResponses(
        open_answers={"q_experience": "J'ai construit des tableaux de bord.", "q_aspiration": "Je veux faire du NLP."},
        likert={"B01": 4},
        guided={"g1": True},
        tools=["Python"],
        interest_blocks=["B03"],
    )


def test_ablate_complet_keeps_everything(full_responses):
    assert ablate(full_responses, "complet") is full_responses


def test_ablate_texte_removes_declarative_answers(full_responses):
    out = ablate(full_responses, "texte")
    assert out.likert == {} and out.guided == {} and out.tools == []
    assert out.open_answers == full_responses.open_answers


def test_ablate_preuves_also_removes_aspirations(full_responses):
    out = ablate(full_responses, "preuves")
    assert "q_aspiration" not in out.open_answers
    assert "q_experience" in out.open_answers
    assert out.interest_blocks == []


def test_ablate_rejects_unknown_mode(full_responses):
    with pytest.raises(ValueError):
        ablate(full_responses, "inconnu")


# --- Évaluation sur les vrais jeux de données ---------------------------------


def test_evaluate_profiles_returns_one_valid_rank_per_profile(tfidf_matcher, reference):
    profiles = load_test_profiles()[:4]
    df = evaluate_profiles(tfidf_matcher, profiles)
    assert len(df) == 4
    assert df["rang"].between(1, len(reference.jobs)).all()
    assert set(df["attendu"]) <= {j.job_id for j in reference.jobs}


def test_evaluate_paraphrases_ranks_are_valid(tfidf_matcher, reference):
    paraphrases = pd.read_csv(EVAL_DIR / "paraphrases.csv").head(10)
    df = evaluate_paraphrases(tfidf_matcher, paraphrases)
    assert len(df) == 10
    assert df["rang"].between(1, len(reference.competencies)).all()


def test_negations_create_no_evidence(tfidf_matcher):
    """Les règles de polarité : « Je n'ai jamais écrit de requête SQL » ne prouve pas SQL."""
    negations = pd.read_csv(EVAL_DIR / "negations.csv")
    df = evaluate_negations(tfidf_matcher, negations)
    assert len(df) == len(negations)
    assert not df["preuve_créée"].any()


def test_with_reference_text_does_not_modify_the_original(tfidf_matcher):
    before = tfidf_matcher.competency_embeddings.copy()
    clone = with_reference_text(tfidf_matcher, "nom")
    assert clone.competency_embeddings.shape[0] == before.shape[0]
    assert np.array_equal(tfidf_matcher.competency_embeddings, before)


# --- Calibration -------------------------------------------------------------


def test_calibration_gives_ordered_thresholds(reference, demo_profiles):
    # Moteur à part : calibrate_encoder modifie l'encodeur, on ne touche pas à celui des autres tests.
    matcher = SkillMatcher(reference, build_tfidf_encoder(reference))
    stats = calibration_statistics(matcher, demo_profiles)
    assert stats.floor <= stats.ceiling
    tau0, tau1 = calibrate_encoder(matcher, demo_profiles)
    assert matcher.encoder.calibration == (tau0, tau1)
    assert tau0 == pytest.approx(stats.floor, abs=1e-3)
