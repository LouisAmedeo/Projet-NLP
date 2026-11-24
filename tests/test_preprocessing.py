"""Tests du prétraitement : normalisation, segmentation, tokenisation lexicale, polarité."""

import pytest

from skillmatch.preprocessing import (
    lexical_tokens,
    normalize_text,
    sentence_polarity,
    split_on_contrast,
    split_sentences,
)


def test_normalize_removes_bullets_and_extra_spaces():
    text = "- Python   et SQL\n• Docker\n\n"
    assert normalize_text(text) == "Python et SQL\nDocker"


def test_normalize_handles_empty():
    assert normalize_text("") == ""


def test_split_sentences_on_punctuation_and_newlines():
    text = "J'ai nettoyé des données. J'ai fait des dashboards !\nPuis du machine learning"
    assert split_sentences(text) == [
        "J'ai nettoyé des données",
        "J'ai fait des dashboards !",
        "Puis du machine learning",
    ]


def test_split_sentences_drops_tiny_fragments():
    assert split_sentences("Oui. J'utilise Python tous les jours.") == ["J'utilise Python tous les jours"]


def test_coordinated_clauses_with_new_subject_are_split():
    text = "J'écris des requêtes pour croiser les tables clients, et j'utilise Power BI pour les rapports."
    assert split_sentences(text) == [
        "J'écris des requêtes pour croiser les tables clients",
        "j'utilise Power BI pour les rapports",
    ]


def test_short_coordination_is_kept_whole():
    # Un "et" sans nouveau sujet, ou un morceau trop court : on ne coupe pas.
    assert split_sentences("J'ai nettoyé et visualisé les données de ventes") == [
        "J'ai nettoyé et visualisé les données de ventes"]


def test_clause_with_object_pronoun_is_not_split():
    # "je l'ai réadapté" parle du réseau d'avant : si on coupe, la phrase ne veut plus rien dire.
    text = "Je suis parti d'un réseau déjà entraîné sur des images et je l'ai réadapté à nos photos"
    assert split_sentences(text) == [text]


def test_long_sentence_is_chunked():
    long = ", ".join(f"j'ai réalisé la tâche numéro {i}" for i in range(12))
    chunks = split_sentences(long, max_words=20)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 20 for c in chunks)


def test_lexical_tokens_lowercase_no_accents_no_stopwords():
    assert lexical_tokens("J'ai créé des Modèles et des API") == ["cree", "modeles", "api"]


# --- Règles de polarité (négation / intention) ------------------------------------
@pytest.mark.parametrize("sentence", [
    "Je n'ai jamais écrit de requête SQL.",
    "Je ne connais pas Docker ni Kubernetes.",
    "Aucune expérience en traitement du langage.",
    "Pas encore de projet en vision par ordinateur.",
    "I have never used PyTorch.",
    "I don't know Spark.",
])
def test_negations_are_detected(sentence):
    assert sentence_polarity(sentence) == "négation"


@pytest.mark.parametrize("sentence", [
    "J'aimerais apprendre Docker et Kubernetes.",
    "Je voudrais me former au deep learning.",
    "I would like to learn MLOps.",
])
def test_intentions_are_detected(sentence):
    assert sentence_polarity(sentence) == "intention"


@pytest.mark.parametrize("sentence", [
    "J'ai fait pas mal de SQL en stage.",            # « pas mal » = beaucoup
    "Je n'hésite pas à présenter mes résultats.",    # tournure affirmative
    "Je ne fais que du SQL depuis deux ans.",        # « ne … que » = restriction, pas négation
    "Non seulement j'ai nettoyé les données, j'ai aussi entraîné le modèle.",
    "Je présente mes résultats sans jargon.",
])
def test_false_negations_stay_affirmations(sentence):
    assert sentence_polarity(sentence) == "affirmation"


def test_contrast_splits_only_when_polarity_changes():
    mixed = "J'utilise Python et pandas tous les jours, mais je n'ai jamais fait de deep learning."
    assert split_on_contrast(mixed) == ["J'utilise Python et pandas tous les jours",
                                        "je n'ai jamais fait de deep learning."]
    same = "J'utilise Python, mais aussi R pour les statistiques."
    assert split_on_contrast(same) == [same]


# --- Cas limites (texte vide, emojis, phrases très longues, caractères exotiques) ---------------


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t", "...", "!!! ???", "-", "• \n • "])
def test_split_sentences_on_empty_or_punctuation_only_text(text):
    assert split_sentences(text) == []


def test_split_sentences_ignores_emoji_only_fragments():
    assert split_sentences("😀😀 🎉🎉. 🚀 🚀") == []


def test_split_sentences_keeps_a_sentence_with_emojis_and_text():
    sentences = split_sentences("J'adore Python 😀 et je fais du SQL 🚀 tous les jours.")
    assert sentences == ["J'adore Python 😀 et je fais du SQL 🚀 tous les jours"]


def test_normalize_keeps_emojis_and_accents():
    assert normalize_text("  Données 😀  ") == "Données 😀"


def test_normalize_unifies_curly_apostrophes():
    assert normalize_text("J’utilise l’API") == "J'utilise l'API"


def test_very_long_sentence_is_cut_below_max_words():
    text = "J'ai fait de l'analyse de données, " * 30
    sentences = split_sentences(text, max_words=40)
    assert len(sentences) > 1
    assert all(len(s.split()) <= 40 for s in sentences)


def test_very_long_sentence_without_any_separator_is_still_cut():
    sentences = split_sentences("mot " * 100, max_words=40)
    assert [len(s.split()) for s in sentences] == [40, 40, 20]


def test_nothing_is_lost_when_a_long_sentence_is_cut():
    text = " ".join(f"mot{i}" for i in range(95))
    rebuilt = " ".join(split_sentences(text, max_words=40))
    assert rebuilt.split() == text.split()


def test_lexical_tokens_on_empty_or_symbol_only_text():
    assert lexical_tokens("") == []
    assert lexical_tokens("😀 !!! ???") == []


def test_lexical_tokens_keeps_c_plus_plus_and_c_sharp_and_drops_accents():
    assert lexical_tokens("Éléphant C++ C#") == ["elephant", "c++", "c#"]


def test_sentence_polarity_of_empty_or_emoji_text_is_affirmation():
    assert sentence_polarity("") == "affirmation"
    assert sentence_polarity("😀") == "affirmation"


def test_sentence_polarity_with_emoji_still_detects_negation():
    assert sentence_polarity("Je n'ai jamais utilisé Spark 😅") == "négation"


def test_split_on_contrast_of_empty_sentence_keeps_it_whole():
    assert split_on_contrast("") == [""]
