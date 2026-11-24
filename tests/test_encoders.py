"""Tests des encodeurs TF-IDF et SBERT, et des fonctions de similarité.

Les tests SBERT sont marqués `slow` (ils chargent le modèle, ~470 Mo au premier lancement) :
pour les ignorer, lancer `pytest -m "not slow"`.
"""

from __future__ import annotations

import numpy as np
import pytest

from skillmatch import TextEncoder, build_tfidf_encoder, reference_corpus
from skillmatch.encoders import cosine_matrix, l2_normalize

# --- Fonctions de similarité -------------------------------------------------


def test_l2_normalize_gives_unit_rows_and_keeps_zero_rows():
    m = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    out = l2_normalize(m)
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.allclose(out[1], [0.0, 0.0])  # pas de division par zéro


def test_cosine_matrix_shape_and_values():
    a = l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    b = l2_normalize(np.array([[1.0, 0.0], [1.0, 1.0], [-1.0, 0.0]], dtype=np.float32))
    sim = cosine_matrix(a, b)
    assert sim.shape == (2, 3)
    assert sim[0, 0] == pytest.approx(1.0)
    assert sim[0, 1] == pytest.approx(np.sqrt(0.5))
    assert sim[0, 2] == pytest.approx(-1.0)


def test_cosine_matrix_with_empty_input():
    a = np.zeros((0, 4), dtype=np.float32)
    b = np.ones((3, 4), dtype=np.float32)
    assert cosine_matrix(a, b).shape == (0, 3)


# --- TF-IDF ------------------------------------------------------------------


@pytest.fixture(scope="module")
def tfidf(reference):
    return build_tfidf_encoder(reference)


def test_tfidf_respects_the_encoder_interface(tfidf):
    assert isinstance(tfidf, TextEncoder)
    low, high = tfidf.calibration
    assert low < high


def test_tfidf_vectors_are_normalized(tfidf):
    vectors = tfidf.encode(["Je fais du machine learning avec Python", "Je construis des tableaux de bord"])
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_tfidf_empty_input_and_unknown_words(tfidf):
    assert tfidf.encode([]).shape[0] == 0
    unknown = tfidf.encode(["zzzz qqqq"])
    assert np.allclose(unknown, 0.0)  # aucun mot connu : vecteur nul, pas d'erreur


def test_tfidf_identical_texts_have_cosine_one(tfidf):
    v = tfidf.encode(["analyse de données avec SQL", "analyse de données avec SQL"])
    assert cosine_matrix(v[:1], v[1:])[0, 0] == pytest.approx(1.0, abs=1e-5)


def test_tfidf_needs_common_words(tfidf):
    """La limite des mots-clés : des synonymes sans mot commun donnent un cosinus nul."""
    v = tfidf.encode(["vision par ordinateur", "repérer des défauts sur des photos"])
    assert cosine_matrix(v[:1], v[1:])[0, 0] == pytest.approx(0.0, abs=1e-6)


def test_reference_corpus_covers_competencies_and_jobs(reference):
    corpus = reference_corpus(reference)
    assert len(corpus) == len(reference.competencies) + len(reference.jobs)
    assert all(text.strip() for text in corpus)


# --- SBERT (lent) ------------------------------------------------------------


@pytest.fixture(scope="module")
def sbert():
    pytest.importorskip("sentence_transformers")
    from skillmatch import SentenceTransformerEncoder

    return SentenceTransformerEncoder()


@pytest.mark.slow
def test_sbert_vectors_are_normalized(sbert):
    vectors = sbert.encode(["J'entraîne des modèles de deep learning", "Je gère une équipe commerciale"])
    assert vectors.shape == (2, sbert.dimension)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    assert sbert.encode([]).shape == (0, sbert.dimension)


@pytest.mark.slow
def test_sbert_understands_synonyms_where_tfidf_fails(sbert):
    """Ce que TF-IDF ne voit pas : le sens sans mot commun."""
    v = sbert.encode(["vision par ordinateur", "repérer des défauts sur des photos", "rédiger un contrat de vente"])
    close = cosine_matrix(v[:1], v[1:2])[0, 0]
    far = cosine_matrix(v[:1], v[2:3])[0, 0]
    assert close > far


@pytest.mark.slow
def test_sbert_cache_returns_same_vectors(sbert):
    first = sbert.encode(["Je fais du SQL"])
    second = sbert.encode(["Je fais du SQL"])
    assert np.array_equal(first, second)
