"""Banc d'essai des bonus IA générative (explication par LLM + questions RAG).

Usage (un LLM doit répondre, sinon tout passe en repli) :
    python scripts/banc_llm.py                       # DEEPSEEK_API_KEY dans .env → API DeepSeek
    ollama pull qwen2.5:3b && python scripts/banc_llm.py
    SKILLMATCH_LLM_URL=http://127.0.0.1:8094/v1 python scripts/banc_llm.py  # llama.cpp

Pour chacun des 12 profils de démonstration, on demande au LLM d'expliquer le 1er
métier recommandé, puis on pose 4 questions (dont une hors sujet). Le script relève
ce que le vérificateur a accepté ou rejeté et écrit `docs/BONUS_LLM.md`.

Le taux d'acceptation mesure le respect du contrat ; la justesse du contenu accepté
se relit à la main (les textes sont reproduits dans le fichier généré).
"""

from __future__ import annotations

import logging
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skillmatch import SentenceTransformerEncoder, SkillMatcher, load_demo_profiles, load_reference  # noqa: E402
from skillmatch.llm import answer_question, detect_llm, explain_with_llm  # noqa: E402
from skillmatch.rag import ReferenceIndex  # noqa: E402

OUTPUT = ROOT / "docs" / "BONUS_LLM.md"
QUESTIONS = [
    "Qu'est-ce qui distingue un Data Engineer d'un ingénieur MLOps ?",   # routeur déterministe
    "Comment mesurer la qualité d'un modèle de classification ?",        # RAG + LLM
    "Qu'est-ce que le RAG et à quoi ça sert ?",                          # sources trop pauvres → extractif
    "Quelle est la recette de la tarte tatin ?",                         # hors sujet → refus sans LLM
]


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    # --- Étape 1 : moteur, index RAG et client LLM -------------------------------
    reference = load_reference()
    matcher = SkillMatcher(reference, SentenceTransformerEncoder())
    index = ReferenceIndex(reference, matcher.encoder)
    client = detect_llm()
    model = client.name if client else "aucun (repli sans LLM)"
    print("LLM :", model, "| index :", index.backend)

    # --- Étape 2 : explications (bonus A) ------------------------------------------
    rows, texts = [], []
    for profile in load_demo_profiles():
        result = matcher.analyze(profile["responses"])
        rec = result.top_recommendations[0]
        answer = explain_with_llm(result, rec, reference, index, client)
        rejected = len([p for p in answer.problems if p.startswith("tentative")])
        rows.append([profile["label"], rec.title, "oui" if answer.used_llm else "non (repli)",
                     f"{answer.seconds:.0f} s", "; ".join(answer.problems) or "—"])
        texts.append(f"### {profile['label']} → {rec.title}\n\n" + (answer.text if answer.used_llm else
                     "*Repli : explication à base de règles affichée.*"))
        print(f"{profile['label']:45s} accepté={answer.used_llm} rejets={rejected} {answer.seconds:.1f}s")

    # --- Étape 3 : questions (bonus C) ------------------------------------------------
    q_rows, q_texts = [], []
    for question in QUESTIONS:
        answer = answer_question(question, reference, index, client)
        q_rows.append([question, answer.route, f"{answer.seconds:.0f} s", "; ".join(answer.problems) or "—"])
        q_texts.append(f"**{question}** — *{answer.route}*\n\n{answer.text}")

    accepted = sum(r[2] == "oui" for r in rows)
    lines = ["# Bonus IA générative — banc d'essai", "",
             f"*Généré par `python scripts/banc_llm.py` le {date.today():%d/%m/%Y} — modèle : {model}.*", "",
             f"**Explications acceptées par le vérificateur : {accepted}/{len(rows)}** "
             "(sinon repli automatique sur l'explication à base de règles).", "",
             "| Profil | Métier expliqué | Texte du LLM accepté | Durée | Contrôles (tentatives rejetées) |",
             "|---|---|---|---|---|", *["| " + " | ".join(r) + " |" for r in rows], "",
             "## Questions sur le référentiel", "",
             "| Question | Voie | Durée | Contrôles |", "|---|---|---|---|",
             *["| " + " | ".join(r) + " |" for r in q_rows], "",
             "Voies : `référentiel` = routeur déterministe (aucun LLM), `llm` = RAG + LLM vérifié, "
             "`extractif` = passages bruts, `refus` = hors sujet détecté sans LLM.", "",
             "## Textes produits", "", *texts, "", "## Réponses aux questions", "", *q_texts, ""]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {accepted}/{len(rows)} acceptées, écrit {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
