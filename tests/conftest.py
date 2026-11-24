"""Objets partagés par tous les tests : le vrai référentiel (rien à télécharger)."""

from __future__ import annotations

import pytest

from skillmatch import load_reference


@pytest.fixture(scope="session")
def reference():
    return load_reference()
