"""Tests de l'encodeur fastText avec de faux vecteurs (rien à télécharger)."""

from __future__ import annotations

import numpy as np
import pytest

from skillmatch import FastTextEncoder


@pytest.fixture()
def tiny_encoder():
    # Mini vocabulaire fait à la main : "photo" et "image" ont le même sens,
    # "python" est dans une autre direction.
    vocab = ["photo", "image", "python", "j'", "ai", "Spark"]
    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.5, 0.5],
    ], dtype=np.float16)
    return FastTextEncoder(vectors, vocab, corpus=["photo python", "image"], calibration=(0.5, 0.7))


def test_vectors_are_normalized(tiny_encoder):
    emb = tiny_encoder.encode(["une photo", "du python"])
    assert emb.shape == (2, 3)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)


def test_synonyms_are_close_without_common_word(tiny_encoder):
    # Pas de mot en commun, mais les vecteurs sont proches : c'est ce que TF-IDF ne sait pas faire.
    a, b, c = tiny_encoder.encode(["des photos", "une image", "du python"])
    assert a @ b > 0.9
    assert a @ c < 0.1


def test_negation_is_lost(tiny_encoder):
    # Limite connue : "ne" et "pas" sont des mots vides, donc les deux phrases ont le même vecteur.
    a, b = tiny_encoder.encode(["je maîtrise Spark", "je ne maîtrise pas Spark"])
    assert a @ b == pytest.approx(1.0, abs=1e-5)


def test_unknown_words_give_zero_vector(tiny_encoder):
    emb = tiny_encoder.encode(["Kubernetes"])
    assert np.allclose(emb, 0.0)
    assert "Kubernetes" in tiny_encoder.unknown_words


def test_empty_input(tiny_encoder):
    assert tiny_encoder.encode([]).shape == (0, 3)


def test_missing_files_give_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_fasttext"):
        FastTextEncoder.from_files(vectors_path=tmp_path / "x.npy", vocab_path=tmp_path / "x.txt")
