"""SkillMatch : l'interface web, faite avec Streamlit.

Pour lancer :  streamlit run app.py

Les étapes : Accueil -> Profil -> Auto-évaluation -> Expérience pratique ->
Réponses libres -> Résultats. Ce fichier ne fait pas de NLP : il récupère les
réponses (UserResponses), les envoie au moteur skillmatch et affiche le
résultat (AnalysisResult).

Bonus IA générative (facultatif) : si un LLM répond (clé DEEPSEEK_API_KEY dans
`.env`, ou serveur local Ollama), la page Résultats propose des explications
rédigées par le LLM et des questions/réponses sur le référentiel (RAG). Le LLM ne
calcule rien : les scores viennent du moteur, et tout texte est vérifié avant
d'être affiché. Sans LLM, l'appli fonctionne à l'identique (repli à base de règles).

Variables d'environnement utiles pour les tests :
    SKILLMATCH_LLM=off        désactive la détection du LLM
    SKILLMATCH_ENCODER=tfidf  remplace SBERT par TF-IDF (aucun modèle à charger)
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from skillmatch import (  # noqa: E402
    ScoringConfig,
    SentenceTransformerEncoder,
    SkillMatcher,
    UserResponses,
    build_tfidf_encoder,
    load_demo_profiles,
    load_reference,
)
from skillmatch import llm as llm_mod  # noqa: E402
from skillmatch.cv_reader import CVReadError, read_cv  # noqa: E402
from skillmatch import visualization as viz  # noqa: E402
from skillmatch.llm import GeneratedAnswer, answer_question, explain_with_llm  # noqa: E402
from skillmatch.rag import ReferenceIndex  # noqa: E402
from skillmatch.schemas import AnalysisResult, JobRecommendation, ReferenceData  # noqa: E402
from skillmatch.storage import save_submission  # noqa: E402

# Réglages de la page et constantes
st.set_page_config(page_title="SkillMatch", page_icon="🧭", layout="wide")

STEPS = ["Accueil", "Profil", "Auto-évaluation", "Expérience pratique", "Réponses libres", "Résultats"]
LIKERT_LABELS = {1: "1 · Notions", 2: "2 · Débutant", 3: "3 · Intermédiaire", 4: "4 · Avancé", 5: "5 · Expert"}
MIN_WORDS_REQUIRED = 15   # en dessous, pas assez de texte pour analyser quoi que ce soit
MIN_WORDS_ADVISED = 60    # en dessous, on prévient que le résultat sera moins fiable

# Origine d'un texte produit par le module LLM (champ GeneratedAnswer.route).
ROUTE_LABELS = {
    "llm": "Rédigé par l'IA à partir du référentiel, puis vérifié",
    "règles": "Explication à base de règles",
    "référentiel": "Réponse construite directement à partir du référentiel (sans IA)",
    "extractif": "Passages du référentiel les plus proches (l'IA n'a pas été retenue)",
    "refus": "Question hors du périmètre du référentiel",
}
# Questions suggérées : libellé court du bouton → question complète envoyée.
SUGGESTED_QUESTIONS = {
    "Data Engineer ou MLOps ?": "Qu'est-ce qui distingue un Data Engineer d'un ingénieur MLOps ?",
    "Évaluer un modèle de classification": "Comment mesurer la qualité d'un modèle de classification ?",
    "Ce qui me manque pour mon métier n°1": "Quelles compétences me manquent pour mon premier métier recommandé ?",
}

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      .sm-card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 1rem 1.1rem;}
      .sm-rank {font-size: .8rem; opacity: .7; text-transform: uppercase; letter-spacing: .05em;}
      .sm-title {font-size: 1.15rem; font-weight: 600; margin: .15rem 0 .35rem;}
      .sm-score {font-size: 2rem; font-weight: 700;}
      /* --- Page Résultats ------------------------------------------------------ */
      .sm-hero {border-radius: 16px; padding: 1.4rem 1.6rem; border: 1px solid rgba(59,111,212,.35);
                background: linear-gradient(135deg, rgba(59,111,212,.10), rgba(59,111,212,.02));}
      .sm-kicker {font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; opacity: .75;}
      .sm-hero-title {font-size: 2.1rem; font-weight: 700; line-height: 1.15; margin: .25rem 0 .5rem;}
      .sm-hero-score {font-size: 3rem; font-weight: 800; line-height: 1;}
      .sm-hero-why {margin-top: .8rem; font-size: 1.02rem; line-height: 1.5;}
      .sm-badge {display: inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .8rem;
                 font-weight: 600; vertical-align: middle;}
      .sm-bar {height: 8px; border-radius: 999px; background: rgba(128,128,128,.18); overflow: hidden;
               margin: .5rem 0 .7rem;}
      .sm-bar > div {height: 100%; border-radius: 999px;}
      .sm-card.sm-top {height: 100%;}
      .sm-card-head {display: flex; justify-content: space-between; align-items: baseline; gap: .5rem;}
      .sm-chip {display: inline-block; padding: .12rem .55rem; margin: .12rem .2rem .12rem 0; border-radius: 999px;
                font-size: .78rem; border: 1px solid; line-height: 1.5;}
      .sm-chip.ok {color: #1f7a50; border-color: rgba(46,158,106,.45); background: rgba(46,158,106,.10);}
      .sm-chip.mid {color: #9a6a12; border-color: rgba(232,163,61,.55); background: rgba(232,163,61,.12);}
      .sm-chip.low {color: #a33b37; border-color: rgba(201,80,75,.45); background: rgba(201,80,75,.08);}
      .sm-label {font-size: .78rem; opacity: .7; margin-top: .4rem;}
      .sm-h {font-size: 1.02rem; font-weight: 650; margin: .6rem 0 .45rem;}
      /* --- Barre latérale ----------------------------------------------------- */
      .sm-brand {font-size: 1.45rem; font-weight: 750; margin-top: .2rem;}
      .sm-brand-sub {font-size: .85rem; opacity: .65; margin-bottom: 1rem;}
      .sm-progress-label {font-size: .78rem; opacity: .7; margin-bottom: .3rem;}
      .sm-progress {height: 6px; border-radius: 999px; background: rgba(128,128,128,.2); overflow: hidden;
                    margin-bottom: .8rem;}
      .sm-progress > div {height: 100%; background: #3B6FD4; border-radius: 999px;}
      .sm-step {display: flex; align-items: center; gap: .55rem; padding: .3rem .5rem; margin: 0 0 .15rem;
                font-size: .95rem; opacity: .5; border-radius: 8px;}
      .sm-step.now {opacity: 1; font-weight: 650; color: #3B6FD4; background: rgba(59,111,212,.10);}
      .sm-dot {display: inline-flex; align-items: center; justify-content: center; width: 1.35rem; height: 1.35rem;
               border-radius: 50%; border: 1.5px solid currentColor; font-size: .72rem; font-weight: 700;}
      .sm-step.now .sm-dot {background: #3B6FD4; color: white; border-color: #3B6FD4;}
      [class*="st-key-nav_"] button {justify-content: flex-start; padding: .3rem .5rem; min-height: 0;
                                     font-size: .95rem; width: 100%;}
      [class*="st-key-nav_"] {margin-bottom: -.6rem;}
      .sm-stat {border: 1px solid rgba(128,128,128,.22); border-radius: 12px; padding: .7rem .9rem; margin-bottom: .6rem;}
      .sm-stat b {font-size: 1.25rem;}
      .sm-quote {border-left: 3px solid rgba(46,158,106,.6); padding: .1rem .7rem; margin: .2rem 0 .7rem;
                 font-size: .92rem; opacity: .85; font-style: italic;}
    </style>
    """,
    unsafe_allow_html=True,
)


# Ce qu'on garde en cache (chargé une seule fois, pas à chaque clic)
@st.cache_resource(show_spinner="Chargement du référentiel…")
def get_reference() -> ReferenceData:
    return load_reference()


@st.cache_resource(show_spinner="Chargement du modèle SBERT (premier lancement : téléchargement ~470 Mo)…")
def get_semantic_matcher() -> SkillMatcher:
    reference = get_reference()
    if os.environ.get("SKILLMATCH_ENCODER", "").lower() == "tfidf":   # tests : rien à télécharger
        return SkillMatcher(reference, build_tfidf_encoder(reference))
    return SkillMatcher(reference, SentenceTransformerEncoder())


@st.cache_resource(show_spinner="Construction de l'index du référentiel (RAG)…")
def get_reference_index() -> ReferenceIndex:
    """Index RAG des passages du référentiel, encodés avec le même modèle que le moteur."""
    return ReferenceIndex(get_reference(), get_semantic_matcher().encoder)


def get_llm_client():
    """Client LLM détecté une fois par session (None = pas de LLM, repli à base de règles).

    Pas de cache global : chaque session voit l'état réel (clé ajoutée, serveur lancé…).
    """
    if "llm_client" not in st.session_state:
        disabled = os.environ.get("SKILLMATCH_LLM", "").lower() in {"off", "0", "false", "non"}
        st.session_state.llm_client = None if disabled else llm_mod.detect_llm()
    return st.session_state.llm_client


@st.cache_resource(show_spinner=False)
def get_lexical_matcher() -> SkillMatcher:
    reference = get_reference()
    return SkillMatcher(reference, build_tfidf_encoder(reference))


@st.cache_data(show_spinner=False)
def get_demo_profiles() -> list[dict]:
    return [{"label": p["label"], "expected_job": p["expected_job"], "responses": p["responses"].to_dict()}
            for p in load_demo_profiles()]


# Mémoire de la session (étape en cours, réponses)
def init_state() -> None:
    st.session_state.setdefault("step", 0)
    st.session_state.setdefault("answers", UserResponses().to_dict())
    st.session_state.setdefault("saved_path", None)


def go_to(step: int) -> None:
    st.session_state.step = step
    st.rerun()


def answers() -> dict:
    return st.session_state.answers


def update_answers(**fields) -> None:
    st.session_state.answers = {**st.session_state.answers, **fields}


# Barre latérale : progression, réglages du scoring et état du LLM
def render_llm_status():
    """Encadré « Assistant IA » : état du LLM, avertissement de confidentialité, interrupteur.

    Renvoie le client à utiliser, ou None si aucun LLM ou si l'utilisateur l'a désactivé.
    """
    st.markdown("**Assistant IA** *(bonus)*")
    client = get_llm_client()
    if client is None:
        st.caption("Aucun LLM détecté : les explications sont produites par des règles. "
                   "Pour l'activer, ajoutez `DEEPSEEK_API_KEY` dans `.env` ou lancez Ollama.")
        if st.button("Détecter à nouveau", width="stretch"):
            st.session_state.pop("llm_client", None)
            st.rerun()
        return None
    st.success(f"Connecté : {client.name}")
    if getattr(client, "is_remote", False):
        st.caption("Attention, API distante : vos phrases et vos scores sont envoyés au fournisseur du modèle "
                   "lorsque vous demandez une explication ou posez une question.")
    enabled = st.toggle("Utiliser l'IA pour les explications et les questions", value=True, key="use_llm")
    return client if enabled else None


def render_sidebar() -> tuple[ScoringConfig, object | None]:
    with st.sidebar:
        st.markdown('<div class="sm-brand">🧭 SkillMatch</div>'
                    '<div class="sm-brand-sub">Cartographie sémantique des compétences</div>',
                    unsafe_allow_html=True)
        current = st.session_state.step
        pct = current / (len(STEPS) - 1) * 100
        st.markdown(f'<div class="sm-progress-label">Étape {current + 1} sur {len(STEPS)}</div>'
                    f'<div class="sm-progress"><div style="width:{pct:.0f}%"></div></div>',
                    unsafe_allow_html=True)
        # Étapes : ✅ faites (cliquables pour y revenir), étape en cours mise en avant, suivantes en gris.
        for i, name in enumerate(STEPS):
            if i < current:
                if st.button(f"✅ {name}", key=f"nav_{i}", type="tertiary", help="Revenir à cette étape"):
                    go_to(i)
            elif i == current:
                st.markdown(f'<div class="sm-step now"><span class="sm-dot">{i + 1}</span>{name}</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="sm-step"><span class="sm-dot">{i + 1}</span>{name}</div>',
                            unsafe_allow_html=True)

        st.divider()
        with st.expander("Paramètres du scoring", expanded=False):
            st.caption("Réglez les poids pour étudier la sensibilité des recommandations.")
            alpha = st.slider("α — poids du texte libre (sémantique)", 0.0, 1.0, 0.7, 0.05,
                              help="S_c = α·sémantique + (1-α)·déclaratif")
            beta = st.slider("β — poids de la couverture des compétences", 0.0, 1.0, 0.8, 0.05,
                             help="Score = β·couverture + (1-β)·affinité d'intérêt")
            lam = st.slider("λ — poids des indices explicites", 0.0, 1.0, 0.5, 0.05,
                            help="déclaratif = λ·(outil/question guidée) + (1-λ)·Likert")
        st.divider()
        client = render_llm_status()
        st.divider()
        if st.button("Recommencer", width="stretch"):
            st.session_state.clear()
            st.rerun()
    config = replace(ScoringConfig(), semantic_weight=alpha, coverage_weight=beta, explicit_weight=lam)
    return config, client


# Étape 0 : Accueil
def render_home() -> None:
    st.title("Quel métier de la Data & de l'IA vous correspond ?")
    st.write(
        "Décrivez votre parcours **avec vos propres mots**. SkillMatch analyse le *sens* de vos "
        "réponses avec un modèle de langue (SBERT), les compare à un référentiel de "
        f"{len(get_reference().competencies)} compétences et {len(get_reference().jobs)} métiers, "
        "puis vous recommande les 3 profils les plus adaptés, avec une explication."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("**1. Questionnaire**  \nProfil, auto-évaluation, questions guidées, texte libre.")
    c2.markdown("**2. Embeddings**  \nChaque phrase est encodée en vecteur sémantique.")
    c3.markdown("**3. Similarité**  \nCosinus entre vos phrases et chaque compétence.")
    c4.markdown("**4. Recommandation**  \nCouverture pondérée par métier, top 3 expliqué.")

    st.divider()
    left, middle, right = st.columns(3, gap="large")
    with left:
        st.subheader("Démarrer")
        st.write("Comptez 5 à 10 minutes. Plus vos réponses libres sont détaillées, plus l'analyse est précise.")
        if st.button("Commencer le questionnaire →", type="primary"):
            go_to(1)
    with middle:
        st.subheader("Partir de mon CV")
        st.write("Déposez votre CV (PDF, ou photo/scan lu par OCR) : on l'analyse directement.")
        file = st.file_uploader("Votre CV", type=CV_TYPES, key="cv_home", label_visibility="collapsed")
        if file is not None and load_cv(file):
            st.success(st.session_state.cv_message)
            if st.button("Analyser mon CV →", type="primary"):
                st.session_state.saved_path = None
                go_to(5)
            if st.button("Compléter avec le questionnaire"):
                go_to(1)
    with right:
        st.subheader("Mode démonstration")
        demos = get_demo_profiles()
        choice = st.selectbox("Profil d'exemple", range(len(demos)), format_func=lambda i: demos[i]["label"])
        if st.button("Charger ce profil"):
            st.session_state.answers = demos[choice]["responses"]
            st.session_state.saved_path = None
            go_to(4)
    st.caption("Vos réponses sont enregistrées localement (JSON) à des fins pédagogiques. "
               "Le pseudonyme est facultatif.")


# Étape 1 : Profil (choix simples et multiples)
def render_profile(reference: ReferenceData) -> None:
    st.header("1 · Votre profil")
    q = reference.questionnaire
    a = answers()
    block_ids = [b.block_id for b in reference.blocks]
    with st.form("form_profile"):
        respondent = st.text_input("Pseudonyme (facultatif)", value=a.get("respondent") or "")
        education = st.selectbox("Niveau d'études", q.education_levels,
                                 index=q.education_levels.index(a["education"])
                                 if a.get("education") in q.education_levels else 2)
        experience = st.radio("Expérience professionnelle en data / IA", q.experience_levels, horizontal=True,
                              index=q.experience_levels.index(a["experience"])
                              if a.get("experience") in q.experience_levels else 0)
        interest_blocks = st.multiselect(
            "Domaines qui vous intéressent (plusieurs choix possibles)", block_ids,
            default=[b for b in a.get("interest_blocks", []) if b in block_ids],
            format_func=lambda b: reference.block(b).name,
        )
        back, nxt = st.columns([1, 1])
        go_back = back.form_submit_button("← Retour")
        go_next = nxt.form_submit_button("Suivant →", type="primary")
    if go_back or go_next:
        update_answers(respondent=respondent.strip() or None, education=education,
                       experience=experience, interest_blocks=interest_blocks)
        go_to(0 if go_back else 2)


# Étape 2 : Auto-évaluation (échelles de Likert)
def render_likert(reference: ReferenceData) -> None:
    st.header("2 · Auto-évaluation")
    st.write("Évaluez votre niveau dans chaque domaine, de 1 (notions) à 5 (expert).")
    a = answers()
    with st.form("form_likert"):
        values: dict[str, int] = {}
        cols = st.columns(2)
        for i, block in enumerate(reference.blocks):
            with cols[i % 2]:
                values[block.block_id] = st.select_slider(
                    block.name, options=list(LIKERT_LABELS), format_func=LIKERT_LABELS.get,
                    value=int(a.get("likert", {}).get(block.block_id, 1)), help=block.description,
                )
        back, nxt = st.columns([1, 1])
        go_back = back.form_submit_button("← Retour")
        go_next = nxt.form_submit_button("Suivant →", type="primary")
    if go_back or go_next:
        update_answers(likert=values)
        go_to(1 if go_back else 3)


# Étape 3 : Questions oui/non et outils (cases à cocher)
def render_practice(reference: ReferenceData) -> None:
    st.header("3 · Expérience pratique")
    a = answers()
    with st.form("form_practice"):
        st.subheader("Questions guidées")
        guided: dict[str, bool] = {}
        for gq in reference.questionnaire.guided_questions:
            choice = st.radio(gq.text, ["Non", "Oui"], horizontal=True, key=f"g_{gq.question_id}",
                              index=1 if a.get("guided", {}).get(gq.question_id) else 0)
            guided[gq.question_id] = choice == "Oui"

        st.subheader("Outils et technologies utilisés")
        selected: list[str] = []
        cols = st.columns(3)
        for i, tool in enumerate(reference.tools):
            if cols[i % 3].checkbox(tool.name, value=tool.name in a.get("tools", []), key=f"t_{i}"):
                selected.append(tool.name)

        back, nxt = st.columns([1, 1])
        go_back = back.form_submit_button("← Retour")
        go_next = nxt.form_submit_button("Suivant →", type="primary")
    if go_back or go_next:
        update_answers(guided=guided, tools=selected)
        go_to(2 if go_back else 4)


# Dépôt d'un CV : son texte part dans la question "q_cv" et passe dans le même pipeline que le reste
CV_TYPES = ["pdf", "png", "jpg", "jpeg"]


def load_cv(file) -> bool:
    """Lit le CV déposé et met son texte dans la question « q_cv ». Renvoie False si ça a raté."""
    data = file.getvalue()
    file_id = hashlib.md5(data).hexdigest()
    # Streamlit relance tout le script à chaque clic : on ne relit le CV que s'il a changé.
    if st.session_state.get("cv_file_id") == file_id:
        return True
    try:
        cv = read_cv(data, file.name)
    except CVReadError as err:
        st.error(str(err))
        return False
    except Exception:  # PDF abîmé, image illisible...
        st.error("Impossible de lire ce fichier. Essayez un autre PDF ou une image plus nette.")
        return False
    st.session_state.cv_file_id = file_id
    update_answers(open_answers={**answers().get("open_answers", {}), "q_cv": cv.text})
    st.session_state.pop("o_q_cv", None)  # sinon la zone de texte garde son ancien contenu
    how = "lu directement dans le PDF" if cv.method == "pdf" else "lu par OCR, vérifiez-le : il peut y avoir des erreurs"
    st.session_state.cv_message = f"CV {how} ({len(cv.text.split())} mots)."
    return True


def render_cv_upload() -> None:
    """Le dépôt de CV à l'étape 4, au-dessus des questions ouvertes."""
    file = st.file_uploader("Déposez votre CV (facultatif)", type=CV_TYPES, key="cv_step4",
                            help="Le texte du CV est ajouté à vos réponses et analysé comme le reste. "
                                 "Un scan ou une photo passe par l'OCR (Tesseract).")
    if file is not None and load_cv(file):
        st.success(st.session_state.cv_message + " Il est dans « Texte de votre CV » ci-dessous.")


# Étape 4 : Questions ouvertes (c'est là que se fait l'analyse sémantique)
def render_open(reference: ReferenceData) -> None:
    st.header("4 · Racontez votre parcours")
    st.info("C'est **ici** que se joue l'analyse sémantique : décrivez concrètement ce que vous avez fait, "
            "avec vos mots. Inutile d'utiliser des mots-clés : le modèle comprend les paraphrases.")
    render_cv_upload()
    a = answers()
    with st.form("form_open"):
        texts: dict[str, str] = {}
        for oq in reference.questionnaire.open_questions:
            label = oq.text + ("  *(aspirations)*" if oq.purpose == "interests" else "")
            texts[oq.question_id] = st.text_area(label, value=a.get("open_answers", {}).get(oq.question_id, ""),
                                                 help=oq.help, height=220 if oq.question_id == "q_cv" else 110,
                                                 key=f"o_{oq.question_id}")
        back, nxt = st.columns([1, 1])
        go_back = back.form_submit_button("← Retour")
        go_next = nxt.form_submit_button("Analyser mon profil", type="primary")

    if go_back:
        update_answers(open_answers=texts)
        go_to(3)
    if go_next:
        update_answers(open_answers=texts)
        responses = UserResponses.from_dict(answers())
        skill_qids = {q.question_id for q in reference.questionnaire.open_questions if q.purpose == "skills"}
        n_words = responses.word_count(skill_qids)
        # On bloque si la personne n'a pas assez écrit : sans texte, pas d'analyse sémantique.
        if n_words < MIN_WORDS_REQUIRED:
            st.error(f"Vos réponses libres ne contiennent que {n_words} mot(s). "
                     f"Écrivez au moins {MIN_WORDS_REQUIRED} mots pour permettre l'analyse sémantique.")
            return
        if n_words < MIN_WORDS_ADVISED:
            st.toast(f"Réponses courtes ({n_words} mots) : l'analyse sera moins précise.", icon="⚠️")
        st.session_state.saved_path = None
        go_to(5)


# Étape 5 : Résultats
LEVEL_COLORS = {"Adéquation forte": "#2E9E6A", "Adéquation partielle": "#E8A33D", "Adéquation faible": "#8A94A6"}
STATUS_CHIP = {"acquise": "ok", "partielle": "mid", "à développer": "low"}


def _esc(text: str) -> str:
    """Échappe le texte inséré dans du HTML (titres, et surtout phrases saisies par l'utilisateur)."""
    return html.escape(str(text), quote=True)


def level_badge(level: str) -> str:
    color = LEVEL_COLORS.get(level, "#8A94A6")
    return (f'<span class="sm-badge" style="color:{color};border:1px solid {color};'
            f'background:{color}1A">{_esc(level)}</span>')


def score_bar(score: float, color: str) -> str:
    width = min(max(score, 0.0), 1.0) * 100
    return f'<div class="sm-bar"><div style="width:{width:.0f}%;background:{color}"></div></div>'


def chip(text: str, kind: str) -> str:
    return f'<span class="sm-chip {kind}">{_esc(text)}</span>'


def strengths_sentence(rec: JobRecommendation, reference: ReferenceData) -> str:
    """« Pourquoi en une phrase » : les 2 premiers points forts et la principale lacune."""
    names = [f"<b>{_esc(reference.competency(c).name)}</b>" for c in rec.strengths[:2]]
    parts = []
    if names:
        parts.append("Vos réponses démontrent surtout " + " et ".join(names) + ".")
    if rec.gaps:
        parts.append(f"Point à renforcer : <b>{_esc(reference.competency(rec.gaps[0]).name)}</b>.")
    else:
        parts.append("Aucune compétence cœur de ce métier ne vous manque.")
    return " ".join(parts)


def render_hero(result: AnalysisResult, reference: ReferenceData) -> None:
    """En-tête : le métier n°1, son score, et l'essentiel en une phrase, avec 3 repères chiffrés."""
    rec = result.top_recommendations[0]
    color = LEVEL_COLORS.get(rec.level, "#3B6FD4")
    scores = result.competency_scores.values()
    acquired = sum(s.status == "acquise" for s in scores)
    partial = sum(s.status == "partielle" for s in scores)
    best_block = max(reference.blocks, key=lambda b: result.block_coverage[b.block_id])
    left, right = st.columns([2.1, 1])
    left.markdown(
        f"""<div class="sm-hero">
          <div class="sm-kicker">Votre métier le plus adapté</div>
          <div class="sm-hero-title">{_esc(rec.title)}</div>
          <span class="sm-hero-score" style="color:{color}">{rec.score:.0%}</span>
          &nbsp; {level_badge(rec.level)}
          {score_bar(rec.score, color)}
          <div class="sm-hero-why">{strengths_sentence(rec, reference)}</div>
        </div>""",
        unsafe_allow_html=True,
    )
    right.markdown(
        f"""<div class="sm-stat"><div class="sm-label">Compétences démontrées</div>
              <b>{acquired + partial} / {len(result.competency_scores)}</b>
              <div class="sm-label">{acquired} acquises · {partial} partielles</div></div>
            <div class="sm-stat"><div class="sm-label">Votre domaine le plus fort</div>
              <b>{_esc(best_block.name)}</b>
              <div class="sm-label">couvert à {result.block_coverage[best_block.block_id]:.0%}</div></div>
            <div class="sm-stat"><div class="sm-label">Preuves trouvées dans vos réponses</div>
              <b>{len(result.evidence)} phrases</b>
              <div class="sm-label">analysées par le modèle de langue</div></div>""",
        unsafe_allow_html=True,
    )


def block_coverage_bars(result: AnalysisResult, reference: ReferenceData):
    """Couverture par domaine en barres triées : plus lisible qu'un radar pour un profil spécialisé."""
    import plotly.graph_objects as go

    blocks = sorted(reference.blocks, key=lambda b: result.block_coverage[b.block_id])
    values = [result.block_coverage[b.block_id] for b in blocks]
    colors = [LEVEL_COLORS["Adéquation forte"] if v >= 0.6 else LEVEL_COLORS["Adéquation partielle"]
              if v >= 0.35 else "#B8C2D3" for v in values]
    fig = go.Figure(go.Bar(x=[v * 100 for v in values], y=[b.name for b in blocks], orientation="h",
                           marker_color=colors, text=[f"{v:.0%}" for v in values], textposition="outside",
                           hovertemplate="%{y} : %{x:.0f} %<extra></extra>"))
    fig.update_xaxes(range=[0, 105], ticksuffix=" %", showgrid=True, gridcolor="rgba(128,128,128,.15)")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), showlegend=False,
                      title=dict(text="Couverture par domaine de compétences", x=0, font=dict(size=15)),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig


def render_recommendation_card(rank: int, rec: JobRecommendation, reference: ReferenceData, container) -> None:
    """Carte du top 3 : rang, score, niveau, 2 points forts et 1 lacune."""
    color = LEVEL_COLORS.get(rec.level, "#3B6FD4")
    chips = "".join(chip(reference.competency(c).name, "ok") for c in rec.strengths[:2])
    gap = chip(reference.competency(rec.gaps[0]).name, "low") if rec.gaps else '<span class="sm-label">—</span>'
    with container:
        st.markdown(
            f"""<div class="sm-card sm-top">
              <div class="sm-card-head"><span class="sm-rank">N°{rank}</span>
                {level_badge(rec.level)}</div>
              <div class="sm-title">{_esc(rec.title)}</div>
              <div class="sm-score" style="color:{color}">{rec.score:.0%}</div>
              {score_bar(rec.score, color)}
              <div class="sm-label">Points forts</div>{chips or '<span class="sm-label">—</span>'}
              <div class="sm-label">À renforcer</div>{gap}
            </div>""",
            unsafe_allow_html=True,
        )


def lexical_comparison_table(result: AnalysisResult, lexical: AnalysisResult,
                             reference: ReferenceData) -> pd.DataFrame:
    """Pour chaque phrase, on compare la compétence trouvée par SBERT et celle trouvée par TF-IDF."""
    rows = []
    comp_ids = [c.competency_id for c in reference.competencies]
    for i, ev in enumerate(result.evidence):
        s_idx = int(result.similarity_matrix[i].argmax())
        l_row = lexical.similarity_matrix[i]
        l_idx = int(l_row.argmax())
        rows.append({
            "Votre phrase": ev.text,
            "SBERT → compétence": reference.competency(comp_ids[s_idx]).name,
            "cos SBERT": round(float(result.similarity_matrix[i, s_idx]), 2),
            "TF-IDF → compétence": reference.competency(comp_ids[l_idx]).name if l_row.max() > 0 else "— (aucun mot commun)",
            "cos TF-IDF": round(float(l_row.max()), 2),
        })
    return pd.DataFrame(rows)


def analysis_signature(responses: UserResponses, config: ScoringConfig) -> str:
    """Empreinte des réponses + réglages : une explication IA n'est demandée qu'une fois par analyse."""
    payload = json.dumps({"r": responses.to_dict(), "c": config.to_dict()}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def render_generation_footer(answer: GeneratedAnswer, key: str) -> None:
    """Traçabilité discrète d'un texte du module LLM : origine, modèle, durée ; sources dans un popover."""
    parts = [ROUTE_LABELS.get(answer.route, answer.route)]
    if answer.used_llm:
        parts.append(f"{answer.model} · {answer.seconds:.1f} s")
    left, right = st.columns([5, 1.2])
    left.caption(" — ".join(parts))
    if answer.sources:
        with right.popover(f"{len(answer.sources)} sources", width="stretch"):
            st.caption("Passages du référentiel transmis au modèle (similarité avec la question) :")
            for s in answer.sources:
                st.markdown(f"- **{s.passage.title}** `{s.passage.doc_id}` · {s.score:.2f}")


def render_ai_explanation(rank: int, rec: JobRecommendation, result: AnalysisResult, reference: ReferenceData,
                          client, signature: str) -> None:
    """Encadré « L'avis de l'assistant IA » (bonus) : rédigé puis vérifié, sinon repli signalé.

    Le n°1 est rédigé automatiquement ; les suivants à la demande (un appel par clic, mis en cache).
    """
    if client is None:
        return
    cache = st.session_state.setdefault("llm_explanations", {})
    key = f"{signature}:{rec.job_id}"
    with st.container(border=True):
        st.markdown("**L'avis de l'assistant IA**")
        if key not in cache and (rank == 1 or st.button("Demander l'avis de l'IA sur ce métier",
                                                         key=f"explain_{key}")):
            with st.spinner(f"Rédaction par {client.name}…"):
                cache[key] = explain_with_llm(result, rec, reference, get_reference_index(), client)
        answer = cache.get(key)
        if answer is None:
            st.caption("Une explication rédigée à partir de vos phrases et de vos scores, vérifiée avant affichage.")
        elif not answer.used_llm:
            # Texte rejeté par le vérificateur ou LLM injoignable : on le dit, l'explication par règles reste dessous.
            reasons = "; ".join(answer.problems) or "LLM indisponible"
            st.warning(f"Le texte de l'IA n'a pas été retenu ({reasons}). "
                       "L'explication à base de règles ci-dessous reste valable.")
        else:
            st.markdown(answer.text)
            render_generation_footer(answer, key)


def render_job_detail(rank: int, rec: JobRecommendation, result: AnalysisResult, reference: ReferenceData,
                      client, signature: str) -> None:
    """Détail d'un métier : forces (avec la phrase-preuve), lacunes, avis IA, puis graphique des compétences."""
    left, right = st.columns([1, 1.05], gap="large")
    with left:
        st.markdown('<div class="sm-h">Ce qui joue en votre faveur</div>', unsafe_allow_html=True)
        if not rec.strengths:
            st.caption("Aucune compétence requise n'est encore clairement démontrée dans vos réponses.")
        for cid in rec.strengths:
            cs = result.competency_scores[cid]
            core = "compétence cœur" if reference.job(rec.job_id).is_core(cid) else "complémentaire"
            st.markdown(f"{chip(f'{reference.competency(cid).name} · {cs.score:.0%}', STATUS_CHIP[cs.status])}"
                        f' <span class="sm-label">{core}</span>', unsafe_allow_html=True)
            if cs.evidence is not None and cs.semantic >= 0.5:
                st.markdown(f'<div class="sm-quote">« {_esc(cs.evidence.text)} »</div>', unsafe_allow_html=True)
        st.markdown('<div class="sm-h">À renforcer pour ce métier</div>', unsafe_allow_html=True)
        if rec.gaps:
            st.markdown("".join(chip(f"{reference.competency(c).name} · {result.competency_scores[c].score:.0%}",
                                     "low") for c in rec.gaps), unsafe_allow_html=True)
            st.caption("Compétences cœur peu présentes dans vos réponses : décrivez-les si vous les pratiquez, "
                       "sinon ce sont vos axes de progression.")
        else:
            st.caption("Aucune compétence cœur ne manque.")
        with st.expander("Explication détaillée (calcul à base de règles)"):
            st.markdown(rec.explanation)
    with right:
        st.plotly_chart(viz.bar_job_competencies(rec, result, reference), width="stretch",
                        key=f"jobbar_{rec.job_id}")
        st.caption("**En gras** : compétences cœur du métier (comptées double), au-dessus du pointillé. "
                   "Survolez une barre pour voir la part venant de vos phrases et de vos réponses déclaratives.")
    # L'avis de l'IA sur toute la largeur : un texte long se lit mal dans une demi-colonne.
    render_ai_explanation(rank, rec, result, reference, client, signature)


def _take_suggestion() -> None:
    """Rappel des pastilles : mémorise la question complète puis désélectionne la pastille."""
    choice = st.session_state.get("qa_suggest")
    if choice:
        st.session_state.qa_pending = SUGGESTED_QUESTIONS[choice]
    st.session_state.qa_suggest = None


def render_questions(result: AnalysisResult, reference: ReferenceData, client) -> None:
    """Questions/réponses sur les métiers et compétences (RAG), avec ou sans LLM."""
    st.subheader("Une question sur un métier ou une compétence ?")
    st.caption("Réponses fondées uniquement sur le référentiel SkillMatch et sur votre analyse"
               + (", rédigées par l'IA puis vérifiées." if client else
                  " (sans IA : construites à partir du référentiel)."))
    history = st.session_state.setdefault("qa_history", [])

    with st.container(border=True, key="qa_box"):
        # Saisie : champ et bouton sur une même ligne (formulaire sans cadre).
        with st.form("form_question", clear_on_submit=True, border=False):
            field, send = st.columns([6, 1], vertical_alignment="bottom")
            typed = field.text_input("Votre question", label_visibility="collapsed",
                                     placeholder="Posez votre question, ex. : quelle différence entre Data Analyst "
                                                 "et Data Scientist ?")
            submitted = send.form_submit_button("Envoyer", type="primary", width="stretch")
        # Suggestions : pastilles natives (taille adaptée au texte, jamais tronquées). Le choix est
        # consommé dans le rappel puis remis à zéro : une pastille ne reste pas « sélectionnée ».
        st.pills("Suggestions", list(SUGGESTED_QUESTIONS), key="qa_suggest", on_change=_take_suggestion)
        clicked = st.session_state.pop("qa_pending", None)
        question = clicked or (typed.strip() if submitted else "")
        if question:
            with st.spinner("Recherche dans le référentiel…"):
                answer = answer_question(question, reference, get_reference_index(), client, result=result)
            history.insert(0, (question, answer))

        if not history:
            st.caption("Vos questions et leurs réponses s'afficheront ici, la plus récente en premier.")
        for i, (q, answer) in enumerate(history):
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                st.markdown(answer.text)
                render_generation_footer(answer, f"qa_{len(history) - i}")


def render_results(reference: ReferenceData, config: ScoringConfig, client=None) -> None:
    responses = UserResponses.from_dict(answers())
    matcher = get_semantic_matcher()
    with st.spinner("Analyse sémantique en cours…"):
        result = matcher.analyze(responses, config)

    # On sauvegarde les réponses, une seule fois par analyse.
    if st.session_state.saved_path is None:
        st.session_state.saved_path = str(save_submission(responses, result))

    name = f", {responses.respondent}" if responses.respondent else ""
    st.title(f"Vos résultats{name}")
    top = result.top_recommendations

    # 1. L'essentiel : le métier n°1, son score et pourquoi, en une phrase
    render_hero(result, reference)
    st.caption(f"**Comment lire ce score ?** Il mesure à quel point vos réponses couvrent les compétences "
               f"requises par le métier (compétences cœur comptées double) et l'alignement avec vos envies. "
               f"Adéquation **forte** à partir de {config.strong_match:.0%}, **partielle** à partir de "
               f"{config.partial_match:.0%}.")

    # 2. Le top 3 en un coup d'œil
    st.subheader("Vos 3 métiers les plus adaptés")
    for rank, (rec, col) in enumerate(zip(top, st.columns(len(top))), start=1):
        render_recommendation_card(rank, rec, reference, col)

    # 3. Le détail de chaque métier (un onglet par métier)
    st.subheader("Pourquoi ces métiers ?")
    signature = analysis_signature(responses, config)
    job_tabs = st.tabs([f"{rank}. {rec.title}" for rank, rec in enumerate(top, start=1)])
    for rank, (rec, tab) in enumerate(zip(top, job_tabs), start=1):
        with tab:
            render_job_detail(rank, rec, result, reference, client, signature)

    # 4. Le profil complet : tous les blocs et tous les métiers
    st.subheader("Votre profil en un coup d'œil")
    c1, c2 = st.columns(2)
    c1.plotly_chart(block_coverage_bars(result, reference), width="stretch")
    c2.plotly_chart(viz.bar_job_ranking(result, config.top_k), width="stretch")
    st.caption(f"Couverture globale : **{result.global_coverage:.0%}** des 40 compétences du référentiel, tous "
               "métiers confondus. Un profil spécialisé couvre naturellement peu de domaines : c'est le score "
               "**par métier** qui mesure votre adéquation.")

    # 5. Questions / réponses (bonus RAG, fonctionne aussi sans LLM)
    render_questions(result, reference, client)

    # 6. Montrer d'où viennent les scores (pour aller plus loin)
    st.subheader("Comment ces résultats sont obtenus")
    st.caption("Pour les curieux : les étapes de l'analyse sémantique, de vos phrases jusqu'aux scores.")
    tabs = st.tabs(["Carte de similarité", "Carte sémantique", "Sémantique vs lexical",
                    "Détail des compétences", "Radar des blocs", "Données"])
    with tabs[4]:
        radar = viz.radar_block_coverage(result, reference)
        # Échelle ajustée au profil (avec 0–100 %, un profil spécialisé paraît vide) ; graduations entre deux axes.
        peak = max(result.block_coverage.values()) * 100
        radar.update_polars(radialaxis=dict(range=[0, min(100, max(40, math.ceil((peak + 5) / 10) * 10))],
                                            angle=67.5, tickangle=67.5))
        st.plotly_chart(radar, width="stretch")
    tabs = [*tabs[:4], tabs[5]]   # indices des onglets suivants inchangés
    with tabs[0]:
        st.caption("Chaque case = similarité cosinus entre **une de vos phrases** et **une compétence** "
                   "(embeddings SBERT). Le score sémantique d'une compétence est le maximum de sa ligne.")
        st.plotly_chart(viz.similarity_heatmap(result, reference), width="stretch")
        st.dataframe(pd.DataFrame({"Repère": [f"P{i + 1}" for i in range(len(result.evidence))],
                                   "Votre phrase": [e.text for e in result.evidence]}),
                     width="stretch", hide_index=True)
    with tabs[1]:
        st.markdown("**Comment lire cette carte ?** Les 8 domaines de compétences sont placés autour du cercle. "
                    "Chaque phrase est **attirée vers les domaines dont elle est proche par le sens** "
                    "(similarité calculée par le modèle de langue).")
        st.markdown("- Un point **près d'un domaine** parle de ce domaine ; un point **au centre** est une phrase "
                    "générale ou qui mélange plusieurs domaines.\n"
                    "- **P1, P2…** sont vos phrases (mêmes repères que la carte de similarité) ; survolez-les pour "
                    "lire la phrase et la compétence qu'elle démontre le mieux.\n"
                    "- Les petits points pâles sont les 40 compétences du référentiel : chacune se place près de "
                    "son domaine, ce qui montre que le modèle « comprend » le référentiel.\n"
                    "- **Votre profil** indique vers où tire l'ensemble de votre parcours.")
        st.plotly_chart(viz.semantic_map(result, reference, matcher.competency_embeddings),
                        width="stretch")
    with tabs[2]:
        lexical_matcher = get_lexical_matcher()
        lexical = lexical_matcher.analyze(responses, config)
        st.caption("Même moteur, même formule, mais avec une représentation **lexicale** (TF-IDF) : deux textes "
                   "ne sont proches que s'ils partagent les mêmes mots. Les paraphrases lui échappent.")
        st.dataframe(lexical_comparison_table(result, lexical, reference), width="stretch", hide_index=True)
        cmp = pd.DataFrame({
            "Rang": range(1, 6),
            "SBERT (sémantique)": [f"{r.title} ({r.score:.0%})" for r in result.ranking[:5]],
            "TF-IDF (lexical)": [f"{r.title} ({r.score:.0%})" for r in lexical.ranking[:5]],
        })
        st.dataframe(cmp, width="stretch", hide_index=True)
    with tabs[3]:
        rows = []
        for comp in reference.competencies:
            cs = result.competency_scores[comp.competency_id]
            rows.append({
                "Bloc": reference.block(comp.block_id).name,
                "Compétence": comp.name,
                "cos brut": round(cs.semantic_raw, 3),
                "Sémantique": round(cs.semantic, 2),
                "Déclaratif": round(cs.declared, 2),
                "Score": round(cs.score, 2),
                "Statut": cs.status,
                "Phrase-preuve": cs.evidence.text if cs.evidence and cs.semantic > 0 else "",
            })
        st.dataframe(pd.DataFrame(rows).sort_values("Score", ascending=False),
                     width="stretch", hide_index=True)
    with tabs[4]:
        payload = {"responses": responses.to_dict(), "result": result.to_dict()}
        st.download_button("Télécharger mes résultats (JSON)",
                           json.dumps(payload, ensure_ascii=False, indent=2),
                           file_name="skillmatch_resultats.json", mime="application/json")
        st.caption(f"Soumission enregistrée : `{st.session_state.saved_path}`")
        st.json(result.to_dict()["config"])

    st.divider()
    back, download, _ = st.columns([1, 1.3, 2])
    if back.button("← Modifier mes réponses", width="stretch"):
        go_to(4)
    download.download_button("Télécharger mes résultats", json.dumps(
        {"responses": responses.to_dict(), "result": result.to_dict()}, ensure_ascii=False, indent=2),
        file_name="skillmatch_resultats.json", mime="application/json", width="stretch", key="download_bottom")


# Lancement de l'appli
def apply_demo_query() -> None:
    """`?demo=N` ouvre directement les résultats du profil de démonstration n°N (soutenance, captures).

    Ces analyses ne sont pas enregistrées : ce ne sont pas de vraies réponses.
    """
    demo = st.query_params.get("demo")
    if demo is None or st.session_state.get("demo_applied") == demo:
        return
    st.session_state.demo_applied = demo
    demos = get_demo_profiles()
    if demo.isdigit() and int(demo) < len(demos):
        st.session_state.answers = demos[int(demo)]["responses"]
        st.session_state.saved_path = "(profil de démonstration : non enregistré)"
        st.session_state.step = 5


def main() -> None:
    init_state()
    apply_demo_query()
    reference = get_reference()
    config, client = render_sidebar()
    step = st.session_state.step
    if step == 0:
        render_home()
    elif step == 1:
        render_profile(reference)
    elif step == 2:
        render_likert(reference)
    elif step == 3:
        render_practice(reference)
    elif step == 4:
        render_open(reference)
    else:
        render_results(reference, config, client)


main()
