"""Les encodeurs : ils transforment du texte en vecteurs.

Le moteur ne dépend pas d'une librairie précise, juste de l'interface TextEncoder.
Du coup on peut brancher SBERT (le vrai), TF-IDF (pour comparer avec les
mots-clés), fastText (vecteurs de mots, sans contexte) ou un faux encodeur
pour les tests.

Règle à respecter : encode renvoie une matrice (n, d) de vecteurs normalisés
(norme 1). Comme ça, le produit scalaire donne directement le cosinus.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .config import (
    DEFAULT_MODEL_NAME,
    FASTTEXT_CALIBRATION,
    FASTTEXT_VECTORS_PATH,
    FASTTEXT_VOCAB_PATH,
    SBERT_CALIBRATION,
    TFIDF_CALIBRATION,
)
from .preprocessing import STOPWORDS, lexical_normalize, strip_accents

logger = logging.getLogger(__name__)


@runtime_checkable
class TextEncoder(Protocol):
    """Ce que tout encodeur doit avoir."""

    name: str
    calibration: tuple[float, float]  # (tau0, tau1) pour recaler le cosinus entre 0 et 1

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Met chaque ligne à norme 1. Une ligne de zéros reste à zéro (pas de division par zéro)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix, dtype=np.float32), where=norms > 0)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosinus entre toutes les lignes de a et de b (déjà normalisées). Donne une matrice (n, m)."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    return np.clip(a @ b.T, -1.0, 1.0)


class SentenceTransformerEncoder:
    """Encodeur SBERT : un vecteur par phrase, qui tient compte du contexte.

    On garde en mémoire les phrases déjà encodées. Streamlit relance souvent le
    script, donc ça évite de réencoder les mêmes textes à chaque fois.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        calibration: tuple[float, float] = SBERT_CALIBRATION,
        device: str | None = None,
        batch_size: int = 32,
        prefix: str = "",
        label: str | None = None,
    ) -> None:
        # On importe ici et pas en haut du fichier : comme ça les tests marchent même sans torch.
        from sentence_transformers import SentenceTransformer

        logger.info("Chargement du modèle SBERT %s …", model_name)
        self._model = SentenceTransformer(model_name, device=device)
        self.name = label or f"SBERT ({model_name.split('/')[-1]})"
        self.model_name = model_name
        # Certains modèles (famille E5) attendent un préfixe d'instruction (« query: »).
        self._prefix = prefix
        self.calibration = calibration
        self._batch_size = batch_size
        self._cache: dict[str, np.ndarray] = {}

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            vectors = self._model.encode(
                [self._prefix + t for t in missing],
                batch_size=self._batch_size,
                normalize_embeddings=True,  # norme 1, donc cosinus = produit scalaire
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            self._cache.update(zip(missing, vectors.astype(np.float32), strict=True))
        return np.vstack([self._cache[t] for t in texts])


class TfidfEncoder:
    """Encodeur TF-IDF : notre point de comparaison "mots-clés".

    Deux textes sont proches seulement s'ils ont des mots en commun. Ça montre
    bien la limite des mots-clés : "repérer des défauts sur des photos" et
    "vision par ordinateur" n'ont aucun mot commun, donc score nul.
    """

    def __init__(self, corpus: Sequence[str], calibration: tuple[float, float] = TFIDF_CALIBRATION) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            preprocessor=lexical_normalize,
            token_pattern=r"(?u)\b[\w+#]+\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._vectorizer.fit(list(corpus))
        self.name = "TF-IDF (baseline lexicale)"
        self.calibration = calibration

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        n_features = len(self._vectorizer.vocabulary_)
        if not texts:
            return np.zeros((0, n_features), dtype=np.float32)
        matrix = self._vectorizer.transform(texts).toarray().astype(np.float32)
        return l2_normalize(matrix)


class FastTextEncoder:
    """Encodeur fastText : on fait la moyenne des vecteurs des mots de la phrase.

    C'est un embedding "statique" : chaque mot a toujours le même vecteur, peu
    importe la phrase. Il comprend que "image" et "photo" sont proches (ce que
    TF-IDF ne voit pas), mais il ne voit pas le contexte : "modèle" a le même
    vecteur dans "modèle de régression" et dans "modèle de lettre", et l'ordre
    des mots et la négation sont perdus dans la moyenne. C'est justement la
    différence avec SBERT qu'on veut montrer.

    Pour que les mots importants comptent plus, la moyenne est pondérée par
    l'IDF calculé sur le référentiel : "Kubernetes" pèse plus que "travailler".
    On enlève aussi les mots vides ("le", "de", "pour"...).
    """

    # Découpe en mots. "j'ai" donne "j'" et "ai", comme dans le vocabulaire fastText.
    _WORD_RE = re.compile(r"\w+'|[\w+#]+")

    def __init__(self, vectors: np.ndarray, vocab: Sequence[str], corpus: Sequence[str] = (),
                 calibration: tuple[float, float] = FASTTEXT_CALIBRATION) -> None:
        self._vectors = vectors
        self._index = {word: i for i, word in enumerate(vocab)}
        self.name = "fastText (vecteurs de mots)"
        self.calibration = calibration
        self._idf, self._default_idf = self._compute_idf(corpus)
        self._cache: dict[str, np.ndarray] = {}
        self.unknown_words: set[str] = set()  # mots pas trouvés, pour vérifier la couverture

    @classmethod
    def from_files(cls, corpus: Sequence[str] = (), vectors_path: Path = FASTTEXT_VECTORS_PATH,
                   vocab_path: Path = FASTTEXT_VOCAB_PATH) -> FastTextEncoder:
        """Charge les vecteurs créés par scripts/download_fasttext.py."""
        if not vectors_path.exists() or not vocab_path.exists():
            raise FileNotFoundError(
                "Vecteurs fastText introuvables. Lancez d'abord : python scripts/download_fasttext.py")
        logger.info("Chargement des vecteurs fastText …")
        vectors = np.load(vectors_path)
        vocab = vocab_path.read_text(encoding="utf-8").split("\n")
        return cls(vectors, vocab, corpus)

    @property
    def dimension(self) -> int:
        return int(self._vectors.shape[1])

    def _tokens(self, text: str) -> list[str]:
        # On garde les mots sauf les mots vides (comparés en minuscules et sans accents).
        words = self._WORD_RE.findall(text)
        return [w for w in words if strip_accents(w.lower()).rstrip("'") not in STOPWORDS]

    def _compute_idf(self, corpus: Sequence[str]) -> tuple[dict[str, float], float]:
        # IDF classique : un mot présent dans peu de textes du référentiel a un poids fort.
        n_docs = len(corpus)
        doc_freq: dict[str, int] = {}
        for text in corpus:
            for word in {w.lower() for w in self._tokens(text)}:
                doc_freq[word] = doc_freq.get(word, 0) + 1
        idf = {w: float(np.log((1 + n_docs) / (1 + df)) + 1) for w, df in doc_freq.items()}
        # Un mot jamais vu dans le référentiel reçoit le poids maximum (il est rare).
        default = float(np.log(1 + n_docs) + 1)
        return idf, default

    def _lookup(self, word: str) -> int | None:
        # Le vocabulaire fastText fait la différence entre majuscules et minuscules,
        # donc on essaie le mot tel quel, puis en minuscules, puis sans le "s" du pluriel.
        for candidate in (word, word.lower(), word.lower()[:-1] if word.lower().endswith("s") else None):
            if candidate and candidate in self._index:
                return self._index[candidate]
        return None

    def _encode_one(self, text: str) -> np.ndarray:
        total = np.zeros(self.dimension, dtype=np.float32)
        for word in self._tokens(text):
            idx = self._lookup(word)
            if idx is None:
                self.unknown_words.add(word)
                continue
            # Les vecteurs sont stockés en float16 pour prendre moins de place, on repasse en float32 pour le calcul.
            total += self._idf.get(word.lower(), self._default_idf) * self._vectors[idx].astype(np.float32)
        return total  # pas besoin de diviser par le nombre de mots : on normalise juste après

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        for text in texts:
            if text not in self._cache:
                self._cache[text] = l2_normalize(self._encode_one(text)[None, :])[0]
        return np.vstack([self._cache[t] for t in texts])
