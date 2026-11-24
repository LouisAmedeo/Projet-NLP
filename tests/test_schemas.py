"""Tests des schémas : les réponses d'un utilisateur doivent survivre à une sauvegarde JSON."""

import json

import numpy as np

from skillmatch.schemas import (
    AnalysisResult,
    CompetencyScore,
    DiscardedSentence,
    EvidenceSentence,
    UserResponses,
)


def _responses() -> UserResponses:
    return UserResponses(
        respondent="Camille",
        education="Master data",
        experience="2 ans",
        interest_blocks=["B1", "B3"],
        likert={"B1": 4, "B3": 2},
        guided={"G01": True, "G02": False},
        tools=["Python", "Docker"],
        open_answers={"Q1": "J'écris des requêtes SQL.", "Q2": "J'aimerais apprendre Spark."},
    )


def test_to_dict_then_from_dict_gives_the_same_responses():
    original = _responses()
    assert UserResponses.from_dict(original.to_dict()) == original


def test_round_trip_survives_json_serialisation():
    original = _responses()
    restored = UserResponses.from_dict(json.loads(json.dumps(original.to_dict())))
    assert restored == original


def test_from_dict_ignores_unknown_keys():
    data = _responses().to_dict() | {"champ_inconnu": 42}
    assert UserResponses.from_dict(data) == _responses()


def test_from_dict_of_empty_dict_gives_default_responses():
    empty = UserResponses.from_dict({})
    assert empty == UserResponses()
    assert empty.open_answers == {} and empty.tools == []


def test_default_collections_are_not_shared_between_instances():
    a, b = UserResponses(), UserResponses()
    a.tools.append("Python")
    a.open_answers["Q1"] = "texte"
    assert b.tools == [] and b.open_answers == {}


def test_to_dict_returns_a_copy_that_does_not_alias_the_object():
    responses = _responses()
    data = responses.to_dict()
    data["tools"].append("Spark")
    assert "Spark" not in responses.tools


def test_word_count_all_questions_and_filtered():
    responses = _responses()
    assert responses.word_count() == 7
    assert responses.word_count({"Q1"}) == 4
    assert responses.word_count({"inconnue"}) == 0


def test_word_count_without_answers_is_zero():
    assert UserResponses().word_count() == 0


def test_reference_lookups_raise_on_unknown_id(reference):
    for lookup in (reference.block, reference.competency, reference.job):
        try:
            lookup("ZZZ")
        except KeyError:
            continue
        raise AssertionError(f"{lookup.__name__}('ZZZ') aurait dû lever KeyError")


def test_competency_and_job_text_are_not_empty(reference):
    assert all(c.text.strip() for c in reference.competencies)
    assert all(j.text.strip() for j in reference.jobs)


def test_analysis_result_to_dict_is_json_serialisable_and_drops_matrices():
    score = CompetencyScore("C01", 0.5, 0.6, 0.4, 0.55, EvidenceSentence("Je fais du SQL", "Q1"), "partielle")
    result = AnalysisResult(
        encoder_name="test",
        config={"top_k": 3},
        evidence=[EvidenceSentence("Je fais du SQL", "Q1")],
        competency_scores={"C01": score},
        block_coverage={"B1": 0.5},
        global_coverage=0.5,
        ranking=[],
        profile_summary="résumé",
        similarity_matrix=np.zeros((1, 1)),
        evidence_embeddings=np.zeros((1, 2)),
        discarded=[DiscardedSentence("Je n'ai jamais fait de Spark", "Q1", "négation")],
    )
    data = result.to_dict()
    json.dumps(data)  # ne doit pas lever d'exception
    assert "similarity_matrix" not in data and "evidence_embeddings" not in data
    assert data["discarded"][0]["reason"] == "négation"
    assert data["competency_scores"]["C01"]["evidence"]["question_id"] == "Q1"
