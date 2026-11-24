"""Tests du moteur complet (avec TF-IDF pour que ce soit rapide et toujours pareil)."""

import json
from dataclasses import replace

import pytest

from skillmatch.schemas import UserResponses
from skillmatch.storage import save_submission


def test_empty_responses_produce_valid_result(tfidf_matcher):
    result = tfidf_matcher.analyze(UserResponses())
    assert result.evidence == []
    assert len(result.ranking) == 12
    assert all(cs.semantic == 0 for cs in result.competency_scores.values())
    assert 0.0 <= result.global_coverage <= 1.0


def test_top_k_and_sorted_ranking(tfidf_matcher, demo_profiles):
    result = tfidf_matcher.analyze(demo_profiles[0]["responses"])
    scores = [r.score for r in result.ranking]
    assert scores == sorted(scores, reverse=True)
    assert len(result.top_recommendations) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_aspirations_are_not_skill_evidence(tfidf_matcher):
    """Dire "j'aimerais faire du NLP" ne doit pas faire monter la compétence NLP."""
    text = "Je voudrais faire du traitement du langage et des transformers."
    responses = UserResponses(open_answers={"q_aspiration": text})
    result = tfidf_matcher.analyze(responses)
    assert result.evidence == []
    assert result.competency_scores["C23"].semantic == 0


def test_text_evidence_raises_matching_competency(tfidf_matcher):
    base = UserResponses()
    text = "J'écris des requêtes SQL avec des jointures pour agréger les données."
    with_text = UserResponses(open_answers={"q_tools": text})
    before = tfidf_matcher.analyze(base).competency_scores["C02"].score
    after = tfidf_matcher.analyze(with_text).competency_scores["C02"]
    assert after.score > before
    assert after.evidence is not None and "SQL" in after.evidence.text


def test_declared_signals_are_monotonic(tfidf_matcher, demo_profiles):
    responses = demo_profiles[0]["responses"]
    boosted = replace(responses, likert={**responses.likert, "B05": 5}, tools=[*responses.tools, "spaCy / NLTK"])
    s0 = tfidf_matcher.analyze(responses).competency_scores["C21"].score
    s1 = tfidf_matcher.analyze(boosted).competency_scores["C21"].score
    assert s1 > s0


def test_explanations_reference_scores(tfidf_matcher, demo_profiles):
    rec = tfidf_matcher.analyze(demo_profiles[0]["responses"]).top_recommendations[0]
    assert rec.title in rec.explanation
    assert f"{rec.score:.0%}" in rec.explanation
    assert sum(rec.contributions.values()) == pytest.approx(rec.coverage)


def test_submission_is_json_serializable(tfidf_matcher, demo_profiles, tmp_path):
    responses = demo_profiles[0]["responses"]
    path = save_submission(responses, tfidf_matcher.analyze(responses), tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["responses"]["respondent"] == responses.respondent
    assert len(data["result"]["top_recommendations"]) == 3


# --- Règles de polarité et options du pipeline --------------------------------------
def test_negated_sentence_is_not_evidence(tfidf_matcher):
    responses = UserResponses(open_answers={"q_tools": "Je n'ai jamais écrit de requêtes SQL avec des jointures."})
    result = tfidf_matcher.analyze(responses)
    assert result.evidence == []
    assert [d.reason for d in result.discarded] == ["négation"]
    assert result.competency_scores["C02"].semantic == 0


def test_intention_goes_to_interests(tfidf_matcher):
    responses = UserResponses(open_answers={"q_tools": "J'aimerais apprendre Docker et Kubernetes."})
    result = tfidf_matcher.analyze(responses)
    assert result.evidence == []
    assert result.discarded[0].reason == "intention"
    assert "Docker" in result.interest_text
    assert result.ranking[0].interest is not None


def test_mixed_sentence_keeps_affirmative_part(tfidf_matcher):
    text = "J'écris des requêtes SQL avec des jointures, mais je n'ai jamais utilisé Spark."
    result = tfidf_matcher.analyze(UserResponses(open_answers={"q_tools": text}))
    assert [e.text for e in result.evidence] == ["J'écris des requêtes SQL avec des jointures"]
    assert result.competency_scores["C02"].semantic > 0


def test_polarity_filter_can_be_disabled(tfidf_matcher):
    responses = UserResponses(open_answers={"q_tools": "Je n'ai jamais écrit de requêtes SQL avec des jointures."})
    cfg = replace(tfidf_matcher.config, filter_polarity=False)
    assert len(tfidf_matcher.analyze(responses, cfg).evidence) == 1


@pytest.mark.parametrize("option", [{"aggregation": "mean"}, {"segment_sentences": False},
                                    {"use_calibration": False}])
def test_pipeline_ablations_produce_valid_results(tfidf_matcher, demo_profiles, option):
    cfg = replace(tfidf_matcher.config, **option)
    result = tfidf_matcher.analyze(demo_profiles[0]["responses"], cfg)
    assert len(result.top_recommendations) == 3
    assert all(0.0 <= r.score <= 1.0 for r in result.ranking)


def test_unsegmented_answers_give_one_unit_per_answer(tfidf_matcher, demo_profiles):
    responses = demo_profiles[0]["responses"]
    cfg = replace(tfidf_matcher.config, segment_sentences=False, filter_polarity=False)
    n_answers = sum(1 for q in tfidf_matcher.skill_question_ids if responses.open_answers.get(q))
    assert len(tfidf_matcher.extract_evidence(responses, cfg)) == n_answers


def test_csv_export_has_one_row_per_submission(tfidf_matcher, demo_profiles, tmp_path):
    import csv

    from skillmatch.storage import export_csv
    for profile in demo_profiles[:3]:
        save_submission(profile["responses"], tfidf_matcher.analyze(profile["responses"]), tmp_path)
    path = export_csv(tmp_path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 3
    assert {"top1_job", "global_coverage", "likert_B01", "text_q_experience"} <= set(rows[0])
