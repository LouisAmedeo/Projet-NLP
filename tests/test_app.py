"""Tests de l'application Streamlit (streamlit.testing) : parcours complet, LLM et repli.

Rien n'est téléchargé ni envoyé sur le réseau : le moteur utilise TF-IDF
(SKILLMATCH_ENCODER=tfidf) et le LLM est soit désactivé, soit un faux client.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from skillmatch import llm, storage

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class FakeClient:
    """Faux LLM : répond toujours un texte qui ne respecte pas le contrat (→ repli)."""

    name = "faux-llm (API, exemple.org)"
    is_remote = True

    def __init__(self):
        self.calls = 0

    def chat(self, messages, max_tokens=350, temperature=0.2):
        self.calls += 1
        return "Ce métier vous correspond à 99 % sans aucun doute."   # chiffre inventé → rejeté


@pytest.fixture
def app_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SKILLMATCH_ENCODER", "tfidf")
    # Les soumissions sont écrites dans un dossier temporaire, pas dans data/responses
    # (le dossier par défaut est figé dans la signature : on remplace donc la valeur par défaut).
    monkeypatch.setattr(storage.save_submission, "__defaults__", (tmp_path,))
    return monkeypatch


def button(at, label):
    return next(b for b in at.button if b.label == label)


def run_demo_to_results(at):
    """Accueil → profil de démonstration → analyse → page Résultats."""
    at.run()
    button(at, "Charger ce profil").click().run()
    button(at, "Analyser mon profil").click().run()
    assert not at.exception, at.exception
    return at


def all_markdown(at):
    return "\n".join(m.value for m in at.markdown)


def test_home_page_renders(app_env):
    app_env.setenv("SKILLMATCH_LLM", "off")
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert any("Quel métier" in t.value for t in at.title)


def test_full_demo_flow_without_llm(app_env):
    app_env.setenv("SKILLMATCH_LLM", "off")
    at = run_demo_to_results(AppTest.from_file(APP, default_timeout=120))
    assert any("Vos résultats" in t.value for t in at.title)
    assert any("Aucun LLM détecté" in c.value for c in at.sidebar.caption)
    # Sans LLM : explication à base de règles, et aucun bouton « explication IA ».
    assert "Points forts identifiés" in all_markdown(at)
    assert not [b for b in at.button if b.label.startswith("Demander l'avis")]


def test_question_answering_works_without_llm(app_env):
    app_env.setenv("SKILLMATCH_LLM", "off")
    at = run_demo_to_results(AppTest.from_file(APP, default_timeout=120))
    at.text_input[0].input("Qu'est-ce qui distingue un Data Engineer d'un ingénieur MLOps ?")
    button(at, "Envoyer").click().run()
    assert not at.exception
    assert len(at.chat_message) == 2                      # question + réponse
    assert "Data Engineer" in all_markdown(at)


def test_off_topic_question_is_refused(app_env):
    app_env.setenv("SKILLMATCH_LLM", "off")
    at = run_demo_to_results(AppTest.from_file(APP, default_timeout=120))
    at.text_input[0].input("Quelle est la recette de la tarte tatin ?")
    button(at, "Envoyer").click().run()
    assert any("hors du périmètre" in c.value for c in at.caption)


def test_invalid_llm_text_falls_back_to_rules(app_env):
    fake = FakeClient()
    app_env.delenv("SKILLMATCH_LLM", raising=False)
    app_env.setattr(llm, "detect_llm", lambda *a, **k: fake)
    at = run_demo_to_results(AppTest.from_file(APP, default_timeout=120))
    # Le LLM est détecté, la confidentialité est signalée, et l'explication n°1 est demandée.
    assert any("Connecté" in s.value for s in at.sidebar.success)
    assert any("API distante" in c.value for c in at.sidebar.caption)
    assert fake.calls >= 1
    # Le texte avec un pourcentage inventé est rejeté : avertissement + règles affichées.
    assert any("n'a pas été retenu" in w.value for w in at.warning)
    assert "Points forts identifiés" in all_markdown(at)


def test_llm_can_be_switched_off_in_sidebar(app_env):
    fake = FakeClient()
    app_env.delenv("SKILLMATCH_LLM", raising=False)
    app_env.setattr(llm, "detect_llm", lambda *a, **k: fake)
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.toggle[0].set_value(False).run()
    button(at, "Charger ce profil").click().run()
    button(at, "Analyser mon profil").click().run()
    assert not at.exception
    assert fake.calls == 0


def test_demo_query_param_opens_results_without_saving(app_env, tmp_path):
    """`?demo=N` ouvre directement les résultats d'un profil de démonstration, sans l'enregistrer."""
    app_env.setenv("SKILLMATCH_LLM", "off")
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["demo"] = "0"
    at.run()
    assert not at.exception
    assert any("Vos résultats" in t.value for t in at.title)
    assert "Votre métier le plus adapté" in all_markdown(at)        # en-tête de synthèse
    assert list(tmp_path.iterdir()) == []                            # rien d'enregistré
