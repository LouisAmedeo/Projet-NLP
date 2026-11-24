"""Objets partagés par tous les tests : le vrai référentiel et un encodeur rapide (rien à télécharger)."""

from __future__ import annotations

import pytest

from skillmatch import SkillMatcher, build_tfidf_encoder, load_demo_profiles, load_reference


@pytest.fixture(scope="session")
def reference():
    return load_reference()


@pytest.fixture(scope="session")
def demo_profiles():
    return load_demo_profiles()


@pytest.fixture(scope="session")
def tfidf_matcher(reference):
    """Le moteur complet mais avec TF-IDF : c'est rapide et ça donne toujours le même résultat."""
    return SkillMatcher(reference, build_tfidf_encoder(reference))
