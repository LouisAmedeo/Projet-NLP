"""Lecture d'un CV (PDF ou image) pour en tirer du texte.

L'idée : on récupère le texte du CV, puis on le donne au moteur comme une
réponse ouverte de plus. Le moteur ne change pas du tout.

Deux cas :
* PDF "normal" (exporté depuis Word, Canva...) : le texte est déjà dedans,
  on le lit directement avec pypdf. C'est rapide et sans erreur.
* PDF scanné ou photo : le texte n'est qu'une image, il faut de l'OCR
  (Tesseract). L'OCR est facultatif : s'il n'est pas installé, on le dit
  clairement au lieu de planter.
"""

from __future__ import annotations

import io
import re
import shutil
from dataclasses import dataclass

# En dessous de ce nombre de caractères, on considère que le PDF est un scan
# (pas de vrai texte dedans) et on tente l'OCR.
MIN_TEXT_CHARS = 50

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


class CVReadError(Exception):
    """Le CV n'a pas pu être lu (format pas géré, OCR absent, fichier vide...)."""


@dataclass(frozen=True)
class CVText:
    text: str
    method: str  # "pdf" (texte lu directement) ou "ocr"


def clean_cv_text(text: str) -> str:
    """Nettoie le texte brut d'un CV.

    Les PDF coupent souvent les mots en fin de ligne ("transfor-\\nmation")
    et laissent plein d'espaces. On recolle et on simplifie, mais on garde
    les retours à la ligne : le prétraitement s'en sert pour découper en phrases.
    """
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # mot coupé en fin de ligne
    text = re.sub(r"[ \t ]+", " ", text)      # espaces en trop
    lines = [line.strip() for line in text.splitlines() if line.strip()]  # on vire les lignes vides

    # Dans un PDF, un retour à la ligne vient de la mise en page, pas de la fin d'une phrase.
    # Si une ligne ne finit pas par une ponctuation et que la suivante commence par une minuscule,
    # c'est la même phrase : on recolle. Sinon le moteur verrait 3 bouts de phrase sans sens.
    merged: list[str] = []
    for line in lines:
        if merged and not merged[-1].endswith((".", "!", "?", ":", ";")) and line[0].islower():
            merged[-1] += " " + line
        else:
            merged.append(line)
    return "\n".join(merged)


def ocr_available() -> bool:
    """Vrai si on peut faire de l'OCR (le paquet Python ET le programme Tesseract)."""
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None


def _ocr_images(images: list) -> str:
    """OCR sur une liste d'images PIL. On prend le français si Tesseract l'a."""
    if not ocr_available():
        raise CVReadError(
            "Ce CV est une image (scan ou photo) : il faut l'OCR, mais Tesseract n'est pas installé. "
            "Installez-le (macOS : brew install tesseract) ou utilisez un PDF exporté depuis Word.")
    import pytesseract

    langs = set(pytesseract.get_languages(config=""))
    lang = "fra+eng" if {"fra", "eng"} <= langs else "eng"
    return "\n".join(pytesseract.image_to_string(img, lang=lang) for img in images)


def _read_pdf(data: bytes) -> CVText:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    text = clean_cv_text("\n".join(page.extract_text() or "" for page in reader.pages))
    if len(text) >= MIN_TEXT_CHARS:
        return CVText(text, "pdf")

    # Presque pas de texte : c'est un scan. On récupère les images des pages pour l'OCR.
    images = [img.image for page in reader.pages for img in page.images]
    if not images:
        raise CVReadError("Aucun texte trouvé dans ce PDF.")
    return CVText(clean_cv_text(_ocr_images(images)), "ocr")


def _read_image(data: bytes) -> CVText:
    from PIL import Image

    return CVText(clean_cv_text(_ocr_images([Image.open(io.BytesIO(data))])), "ocr")


def read_cv(data: bytes, filename: str) -> CVText:
    """Point d'entrée : renvoie le texte du CV, que ce soit un PDF ou une image."""
    name = filename.lower()
    if name.endswith(".pdf"):
        result = _read_pdf(data)
    elif name.endswith(IMAGE_EXTENSIONS):
        result = _read_image(data)
    else:
        raise CVReadError("Format non géré : déposez un PDF, un PNG ou un JPG.")
    if not result.text:
        raise CVReadError("Le CV a été lu mais aucun texte n'en est sorti.")
    return result
