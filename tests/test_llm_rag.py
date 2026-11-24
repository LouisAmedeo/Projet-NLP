"""Tests des bonus RAG (index du référentiel) et LLM (vérification, substitution, repli).

Aucun modèle n'est téléchargé : l'encodeur est TF-IDF et le LLM est un faux client
qui renvoie des réponses écrites à l'avance.
"""

import pytest

from skillmatch.llm import answer_question, explain_with_llm, render_markers, verify_generation
from skillmatch.rag import ReferenceIndex, build_passages


class FakeLLM:
    """Faux client : renvoie successivement les réponses prévues et garde les messages reçus."""

    name = "faux-llm"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def chat(self, messages, max_tokens=350, temperature=0.2):
        self.calls.append(messages)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(scope="module")
def index(reference, tfidf_matcher):
    return ReferenceIndex(reference, tfidf_matcher.encoder)


@pytest.fixture(scope="module")
def analysed(tfidf_matcher, demo_profiles):
    result = tfidf_matcher.analyze(demo_profiles[0]["responses"])   # Camille, Data Analyst
    return result, result.top_recommendations[0]


def good_answer(rec, reference):
    """Réponse conforme : elle cite des identifiants et reprend le contenu des faits."""
    strength = rec.strengths[0]
    job, comp = reference.job(rec.job_id), reference.competency(strength)
    return (f"Le métier [{rec.job_id}] vous correspond : il {job.description[0].lower()}{job.description[1:]} "
            f"Votre compétence [{strength}] est acquise : {comp.description}")


# --- RAG ---------------------------------------------------------------------------
def test_passages_cover_the_whole_reference(reference):
    passages = build_passages(reference)
    assert len(passages) == len(reference.blocks) + len(reference.competencies) + len(reference.jobs)
    sql = next(p for p in passages if p.doc_id == "C02")
    assert "Data Analyst (cœur)" in sql.text      # les relations sont explicites dans le passage


def test_index_finds_relevant_job(index):
    hits = index.search("infrastructure de données, pipelines d'ingestion, lacs de données et traitements distribués",
                        k=3, kinds={"métier"})
    assert hits[0].passage.doc_id == "J08"
    assert all(h.passage.kind == "métier" for h in hits)


# --- Vérification et substitution -----------------------------------------------------
def test_verification_rejects_digits_unknown_ids_and_foreign_skills(reference):
    allowed = {"J01", "C02"}
    assert verify_generation("Le métier [J01] vous va bien car votre compétence [C02] est acquise et solide chez vous.",
                             allowed, reference, ("J01", "Data Analyst")) == []
    problems = verify_generation("Le métier [J01] à 85 % grâce à [C99] et à la vision par ordinateur, très bien.",
                                 allowed, reference, ("J01", "Data Analyst"))
    joined = " ".join(problems)
    assert "pourcentage" in joined and "C99" in joined and "Vision par ordinateur" in joined


def test_verification_accepts_list_numbers_and_numbers_from_facts(reference):
    facts = "[P1] « J'ai deux ans d'expérience, 3 projets en SQL » [C02] Requêtage SQL"
    text = ("Le métier [J01] vous convient.\n1. Vos 3 projets montrent [C02].\n"
            "2. Continuez sur cette voie avec régularité.")
    assert verify_generation(text, {"J01", "C02", "P1"}, reference, ("J01", "Data Analyst"), facts) == []
    invented = "Le métier [J01] vous convient : vos 12 projets montrent [C02], continuez sur cette voie."
    assert any("12" in p for p in verify_generation(invented, {"J01", "C02"}, reference, ("J01", "Data Analyst"),
                                                     facts))


def test_truncated_generation_is_cut_after_last_sentence():
    from skillmatch.llm import trim_to_last_sentence
    assert trim_to_last_sentence("Première phrase. Deuxième phrase complète. Enfin, il serait") == \
        "Première phrase. Deuxième phrase complète."


def test_markers_are_replaced_by_engine_values(reference, analysed):
    result, rec = analysed
    text = render_markers(f"[{rec.job_id}] grâce à [{rec.strengths[0]}] et [P1].", reference, result)
    assert f"({rec.score:.0%})" in text                  # le score vient du moteur, pas du LLM
    assert result.evidence[0].text in text


# --- Bonus A : explication --------------------------------------------------------------
def test_without_llm_falls_back_to_rule_based(reference, index, analysed):
    result, rec = analysed
    answer = explain_with_llm(result, rec, reference, index, None)
    assert not answer.used_llm and answer.text == rec.explanation
    assert answer.sources and answer.sources[0].passage.doc_id == rec.job_id


def test_valid_llm_answer_is_accepted_and_rendered(reference, index, analysed):
    result, rec = analysed
    client = FakeLLM(good_answer(rec, reference))
    answer = explain_with_llm(result, rec, reference, index, client)
    assert answer.used_llm and answer.verified
    assert rec.title in answer.text and "[" not in answer.text
    prompt = client.calls[0][1]["content"]
    assert "SOURCES DU RÉFÉRENTIEL" in prompt and f"[{rec.job_id}]" in prompt


def test_invalid_answer_is_corrected_on_second_attempt(reference, index, analysed):
    result, rec = analysed
    client = FakeLLM(f"Le métier [{rec.job_id}] vous correspond à 90 %, c'est vraiment un excellent choix pour vous.",
                     good_answer(rec, reference))
    answer = explain_with_llm(result, rec, reference, index, client)
    assert answer.used_llm and len(client.calls) == 2
    assert "pourcentage" in client.calls[1][-1]["content"]   # le LLM reçoit la liste de ses erreurs


def test_twice_invalid_answer_falls_back(reference, index, analysed):
    result, rec = analysed
    bad = "Vous êtes fait pour [J99], sans aucun doute possible, croyez-moi, c'est évident pour tout le monde."
    answer = explain_with_llm(result, rec, reference, index, FakeLLM(bad, bad))
    assert not answer.used_llm and answer.text == rec.explanation
    assert any("J99" in p for p in answer.problems)


def test_llm_error_falls_back(reference, index, analysed):
    result, rec = analysed
    answer = explain_with_llm(result, rec, reference, index, FakeLLM(TimeoutError("trop long")))
    assert not answer.used_llm and answer.text == rec.explanation


# --- Bonus C : questions sur le référentiel --------------------------------------------
def test_question_without_llm_is_extractive(reference, index):
    answer = answer_question("Comment orchestrer des pipelines Airflow et des traitements Spark ?",
                             reference, index, None)
    assert not answer.used_llm and answer.route == "extractif" and "**[" in answer.text


def test_question_citing_jobs_is_answered_from_the_reference(reference, index):
    client = FakeLLM()                      # ne doit jamais être appelé
    answer = answer_question("Qu'est-ce qui distingue un Data Engineer d'un ingénieur MLOps ?",
                             reference, index, client)
    assert answer.route == "référentiel" and client.calls == []
    assert "Propres à Data Engineer" in answer.text and "Pipelines de données ETL/ELT" in answer.text
    single = answer_question("Quelles compétences pour devenir ingénieur NLP ?", reference, index, client)
    assert "Prétraitement du texte" in single.text and "Transformers et modèles de langue" in single.text


def test_consistency_rules_catch_strength_described_as_gap(reference):
    roles = {"C02": "force", "C01": "lacune"}
    text = ("Le métier [J01] vous correspond. Pour progresser, travaillez [C02], une compétence encore peu "
            "présente. Votre maîtrise de [C01] est solide.")
    problems = verify_generation(text, {"J01", "C02", "C01"}, reference, ("J01", "Data Analyst"), "", roles)
    assert any("point fort, pas une lacune" in p for p in problems)
    assert any("axe de progression, pas un point fort" in p for p in problems)


def test_rendering_removes_copies_after_markers(reference, analysed):
    result, rec = analysed
    title = reference.job(rec.job_id).title
    quote = result.evidence[0].text
    text = render_markers(f"Le métier [{rec.job_id}] {title} vous va. Votre phrase [P1] « {quote} » le montre.",
                          reference, result)
    assert text.count(title) == 1 and text.count(quote) == 1


def test_off_topic_question_is_refused_without_llm(reference, index):
    client = FakeLLM()
    answer = answer_question("Quelle est la recette de la tarte tatin ?", reference, index, client)
    assert "ne trouve pas" in answer.text and client.calls == []


def test_question_with_llm_cites_retrieved_passages(reference, index):
    hits = index.search("orchestration de pipelines Airflow dbt", k=4)
    doc = hits[0].passage.doc_id
    # Réponse « fidèle » : elle reprend le contenu du passage retrouvé (ratio d'appui élevé).
    client = FakeLLM(f"D'après [{doc}] : {hits[0].passage.text}")
    answer = answer_question("orchestration de pipelines Airflow dbt", reference, index, client)
    assert answer.used_llm and "[" not in answer.text
    vague = FakeLLM("C'est une excellente question, la réponse dépend surtout de votre motivation personnelle.",
                    "Tout dépend vraiment du contexte de votre entreprise et de votre motivation personnelle.")
    refused = answer_question("orchestration de pipelines Airflow dbt", reference, index, vague)
    assert not refused.used_llm and refused.route == "extractif"     # contenu non appuyé → repli


def test_support_ratio_flags_content_absent_from_sources():
    from skillmatch.llm import support_ratio
    facts = ("Métier Data Analyst : construit des tableaux de bord et des indicateurs. "
             "Requêtage SQL : écrire des requêtes SQL pour extraire et joindre des données.")
    grounded = "Le métier Data Analyst vous correspond : vos requêtes SQL et vos tableaux de bord le montrent."
    invented = "Le métier Data Analyst exige la blockchain, la cryptographie quantique et la robotique industrielle."
    assert support_ratio(grounded, facts) >= 0.8
    assert support_ratio(invented, facts) < 0.3


def test_name_followed_by_another_id_is_rejected(reference):
    text = "Le métier [J09] vous va. Vous pourriez élargir vers Ingénieur MLOps [J12], un métier proche du vôtre."
    problems = verify_generation(text, {"J09", "J12"}, reference, ("J09", "Ingénieur MLOps"))
    assert any("discordants" in p for p in problems)
    ok = "Le métier [J09] vous va. Vous pourriez élargir vers Chef de projet Data / IA [J12], un métier voisin."
    assert not any("discordants" in p for p in verify_generation(ok, {"J09", "J12"}, reference))
