"""Tests du client LLM : choix du serveur, clé d'API (DeepSeek), fichier .env.

Aucun appel réseau : `urllib.request.urlopen` est remplacé par un faux.
"""

import io
import json
import urllib.error

import pytest

from skillmatch import llm
from skillmatch.llm import (
    DEEPSEEK_MODEL,
    DEEPSEEK_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_URL,
    OpenAICompatibleClient,
    client_from_env,
    load_env_file,
)

FAKE_KEY = "sk-test-0000"


class FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def captured(monkeypatch):
    """Remplace urlopen : garde les requêtes envoyées et renvoie une réponse de chat."""
    requests = []

    def fake_urlopen(request, timeout=None):
        requests.append(request)
        payload = {"choices": [{"message": {"content": " Bonjour "}}]}
        return FakeResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    return requests


# --- Choix du serveur selon l'environnement -------------------------------------
def test_without_any_variable_uses_local_ollama():
    client = client_from_env({})
    assert (client.base_url, client.model) == (DEFAULT_LLM_URL, DEFAULT_LLM_MODEL)
    assert not client.is_remote and client._api_key is None


def test_deepseek_key_selects_deepseek_defaults():
    client = client_from_env({"DEEPSEEK_API_KEY": FAKE_KEY})
    assert (client.base_url, client.model) == (DEEPSEEK_URL, DEEPSEEK_MODEL)
    assert client.is_remote
    assert client.name.startswith(f"{DEEPSEEK_MODEL} (API")


def test_explicit_url_and_model_override_deepseek_defaults():
    client = client_from_env({"DEEPSEEK_API_KEY": FAKE_KEY, "SKILLMATCH_LLM_MODEL": "deepseek-reasoner"})
    assert client.model == "deepseek-reasoner" and client.base_url == DEEPSEEK_URL


def test_generic_key_takes_priority():
    client = client_from_env({"DEEPSEEK_API_KEY": FAKE_KEY, "SKILLMATCH_LLM_API_KEY": "autre",
                              "SKILLMATCH_LLM_URL": "https://exemple.org/v1"})
    assert client._api_key == "autre" and client.base_url == "https://exemple.org/v1"


def test_blank_key_is_ignored():
    assert client_from_env({"DEEPSEEK_API_KEY": "   "}).base_url == DEFAULT_LLM_URL


# --- La clé est envoyée, mais jamais affichée -------------------------------------
def test_chat_sends_bearer_token(captured):
    client = OpenAICompatibleClient(DEEPSEEK_URL, DEEPSEEK_MODEL, api_key=FAKE_KEY)
    assert client.chat([{"role": "user", "content": "Salut"}]) == "Bonjour"
    request = captured[0]
    assert request.full_url == f"{DEEPSEEK_URL}/chat/completions"
    assert request.get_header("Authorization") == f"Bearer {FAKE_KEY}"
    assert json.loads(request.data)["model"] == DEEPSEEK_MODEL


def test_local_client_sends_no_authorization(captured):
    OpenAICompatibleClient().chat([{"role": "user", "content": "Salut"}])
    assert captured[0].get_header("Authorization") is None


def test_key_never_appears_in_name_or_repr():
    client = OpenAICompatibleClient(DEEPSEEK_URL, DEEPSEEK_MODEL, api_key=FAKE_KEY)
    assert FAKE_KEY not in client.name and FAKE_KEY not in repr(client)


def test_availability_check_is_authenticated(captured):
    client = OpenAICompatibleClient(DEEPSEEK_URL, DEEPSEEK_MODEL, api_key=FAKE_KEY)
    assert client.available()
    assert captured[0].full_url == f"{DEEPSEEK_URL}/models"
    assert captured[0].get_header("Authorization") == f"Bearer {FAKE_KEY}"


def test_rejected_key_means_unavailable(monkeypatch, caplog):
    def refuse(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    client = OpenAICompatibleClient(DEEPSEEK_URL, DEEPSEEK_MODEL, api_key=FAKE_KEY)
    assert client.available() is False
    assert "refusée" in caplog.text and FAKE_KEY not in caplog.text


def test_detect_llm_returns_none_without_server(monkeypatch, tmp_path):
    for var in ("DEEPSEEK_API_KEY", "SKILLMATCH_LLM_API_KEY", "SKILLMATCH_LLM_URL", "SKILLMATCH_LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(OpenAICompatibleClient, "available", lambda self, timeout=1.5: False)
    assert llm.detect_llm(env_file=tmp_path / "absent.env") is None


# --- Fichier .env -----------------------------------------------------------------
def test_env_file_is_parsed_without_overriding(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# commentaire\n\nDEEPSEEK_API_KEY='sk-fichier'\nexport SKILLMATCH_LLM_MODEL=deepseek-chat\n"
                        "LIGNE_INVALIDE\n", encoding="utf-8")
    environ = {"SKILLMATCH_LLM_MODEL": "deja-defini"}
    added = load_env_file(env_file, environ)
    assert added == {"DEEPSEEK_API_KEY": "sk-fichier"}
    assert environ["SKILLMATCH_LLM_MODEL"] == "deja-defini"


def test_missing_env_file_is_harmless(tmp_path):
    environ = {}
    assert load_env_file(tmp_path / "absent.env", environ) == {} and environ == {}
