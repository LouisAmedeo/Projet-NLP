"""Tests de la lecture de CV (PDF et OCR).

Pas de fichier de test commité : on fabrique un petit PDF à la main (quelques
lignes de syntaxe PDF) et une image avec Pillow. Le test OCR est sauté si
Tesseract n'est pas installé sur la machine.
"""

from __future__ import annotations

import io

import pytest

from skillmatch import UserResponses
from skillmatch.cv_reader import CVReadError, clean_cv_text, ocr_available, read_cv


def make_pdf(lines: list[str]) -> bytes:
    """Fabrique un PDF d'une page avec du vrai texte dedans (comme un CV exporté depuis Word)."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    stream = "BT /F1 11 Tf 50 780 Td 14 TL\n" + "".join(f"({esc(line)}) Tj T*\n" for line in lines) + "ET"
    stream_bytes = stream.encode("cp1252")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Length %d >>\nstream\n" % len(stream_bytes) + stream_bytes + b"\nendstream",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + obj + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref))
    return out.getvalue()


CV_LINES = [
    "Camille Martin - Data Analyst",
    "Stage chez un e-commerçant : j'ai automatisé le reporting mensuel des ventes.",
    "J'ai nettoyé des fichiers clients pleins de doublons et de fautes de saisie.",
    "J'ai construit des tableaux de bord pour suivre les commandes et les retours.",
]


# --- Nettoyage -------------------------------------------------------------------


def test_clean_cv_text_glues_cut_words_and_drops_empty_lines():
    raw = "Transfor-\nmation   des  données\n\n\n  Python  \n"
    assert clean_cv_text(raw) == "Transformation des données\nPython"


def test_clean_cv_text_rebuilds_sentences_cut_by_the_layout():
    raw = "J'ai développé un outil qui repère les pièces défectueuses\nsur les photos de la chaîne.\nCOMPÉTENCES\nPython"
    # la 2e ligne commence par une minuscule : c'est la suite de la phrase
    # "COMPÉTENCES" commence par une majuscule après un point : nouvelle ligne
    assert clean_cv_text(raw) == (
        "J'ai développé un outil qui repère les pièces défectueuses sur les photos de la chaîne.\n"
        "COMPÉTENCES\nPython")


# --- PDF avec du vrai texte ---------------------------------------------------------


def test_text_pdf_is_read_directly_without_ocr():
    cv = read_cv(make_pdf(CV_LINES), "cv.PDF")  # extension en majuscules : ça doit marcher aussi
    assert cv.method == "pdf"
    assert "tableaux de bord" in cv.text
    assert "nettoyé" in cv.text  # les accents passent bien


def test_unknown_format_is_refused():
    with pytest.raises(CVReadError):
        read_cv(b"bonjour", "cv.docx")


def test_pdf_without_text_or_image_gives_clear_error():
    with pytest.raises(CVReadError):
        read_cv(make_pdf([]), "vide.pdf")


# --- Le CV passe bien dans le moteur ----------------------------------------------


def test_cv_text_is_used_as_evidence(tfidf_matcher, reference):
    cv = read_cv(make_pdf(CV_LINES), "cv.pdf")
    result = tfidf_matcher.analyze(UserResponses(open_answers={"q_cv": cv.text}))
    # les phrases du CV deviennent des preuves rattachées à la question "q_cv"
    assert any(e.question_id == "q_cv" for e in result.evidence)
    top3 = [r.job_id for r in result.ranking[:3]]
    analyst = next(j.job_id for j in reference.jobs if j.title == "Data Analyst")
    assert analyst in top3


# --- OCR (scan ou photo) --------------------------------------------------------------


def make_scan(fmt: str) -> bytes:
    """Fabrique une "photo" de CV : du texte dessiné dans une image (PNG, ou PDF scanné)."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1400, 220), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=48)
    draw.text((30, 30), "Python data analysis", fill="black", font=font)
    draw.text((30, 120), "Machine learning projects", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.skipif(not ocr_available(), reason="Tesseract n'est pas installé")
def test_image_cv_goes_through_ocr():
    cv = read_cv(make_scan("PNG"), "photo.png")
    assert cv.method == "ocr"
    assert "Python" in cv.text


@pytest.mark.skipif(not ocr_available(), reason="Tesseract n'est pas installé")
def test_scanned_pdf_falls_back_to_ocr():
    # PDF sans texte, juste une image : la lecture directe ne donne rien, on bascule sur l'OCR
    cv = read_cv(make_scan("PDF"), "scan.pdf")
    assert cv.method == "ocr"
    assert "learning" in cv.text
