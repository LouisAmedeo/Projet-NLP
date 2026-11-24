"""Télécharge les vecteurs fastText français et en garde une version allégée.

Pour lancer :
    python scripts/download_fasttext.py              # garde les 600 000 mots les plus fréquents
    python scripts/download_fasttext.py --words 200000

Le fichier complet (cc.fr.300.vec.gz) fait 1,2 Go et 2 millions de mots.
Les mots y sont rangés du plus fréquent au moins fréquent, donc on lit juste
le début du fichier pendant le téléchargement et on s'arrête quand on a assez
de mots. Avec 200 000 mots il manquait trop de mots techniques (PyTorch, NLP,
MLOps...) et de verbes conjugués, d'où les 600 000 par défaut (~500 Mo à
télécharger). On stocke en float16 pour diviser la taille par deux (~360 Mo) :
la précision perdue ne change rien aux cosinus.

On sauvegarde ensuite dans data/models/ (ignoré par Git) :
  - fasttext_fr_vectors.npy : la matrice des vecteurs (n_mots, 300)
  - fasttext_fr_vocab.txt   : la liste des mots, un par ligne, dans le même ordre
"""

from __future__ import annotations

import argparse
import gzip
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skillmatch.config import FASTTEXT_DIR, FASTTEXT_VECTORS_PATH, FASTTEXT_VOCAB_PATH  # noqa: E402

URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.fr.300.vec.gz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=int, default=600_000, help="nombre de mots à garder")
    args = parser.parse_args()

    FASTTEXT_DIR.mkdir(parents=True, exist_ok=True)
    words: list[str] = []
    vectors = None

    print(f"Téléchargement de {URL} (on garde les {args.words} premiers mots)…")
    with urllib.request.urlopen(URL) as response, gzip.open(response, mode="rt", encoding="utf-8") as fh:
        # La première ligne donne juste la taille : "2000000 300"
        _, dim = map(int, fh.readline().split())
        vectors = np.zeros((args.words, dim), dtype=np.float16)
        for line in fh:
            # Chaque ligne : le mot puis ses 300 valeurs, séparés par des espaces.
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1:
                continue  # ligne bizarre (mot avec un espace dedans), on la saute
            vectors[len(words)] = np.asarray(parts[1:], dtype=np.float32)
            words.append(parts[0])
            if len(words) % 100_000 == 0:
                print(f"  {len(words)} mots lus")
            if len(words) == args.words:
                break  # on a ce qu'il faut, on coupe le téléchargement

    vectors = vectors[: len(words)]
    np.save(FASTTEXT_VECTORS_PATH, vectors)
    FASTTEXT_VOCAB_PATH.write_text("\n".join(words), encoding="utf-8")
    size_mb = FASTTEXT_VECTORS_PATH.stat().st_size / 1e6
    print(f"OK : {len(words)} mots, dimension {vectors.shape[1]}, {size_mb:.0f} Mo -> {FASTTEXT_DIR}")


if __name__ == "__main__":
    main()
