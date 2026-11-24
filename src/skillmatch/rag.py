"""Bonus C — Recherche dans le référentiel pour le RAG (génération augmentée par récupération).

Le référentiel (blocs, compétences, métiers) est découpé en **passages** courts,
chacun identifié par son ID (`B05`, `C11`, `J03`). Les passages sont encodés avec
**le même encodeur SBERT** que le moteur, puis indexés dans FAISS (produit
scalaire sur vecteurs normalisés = similarité cosinus, recherche exacte).

Si `faiss` n'est pas installé, une recherche NumPy équivalente prend le relais :
le résultat est identique (index exact), seule la vitesse diffère — sans
importance pour ~60 passages, mais FAISS permettrait de passer à un référentiel
de type ROME/ESCO (des milliers de fiches).

Ce module ne génère aucun texte : il fournit les passages qui servent de
**sources vérifiables** au LLM (`llm.py`) et, sans LLM, une réponse extractive.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .encoders import TextEncoder
from .schemas import ReferenceData

logger = logging.getLogger(__name__)

PassageKind = Literal["bloc", "compétence", "métier"]


@dataclass(frozen=True)
class Passage:
    """Unité de connaissance du référentiel, citable par son identifiant."""

    doc_id: str
    kind: PassageKind
    title: str
    text: str


@dataclass(frozen=True)
class Retrieved:
    passage: Passage
    score: float  # similarité cosinus avec la requête


def build_passages(reference: ReferenceData) -> list[Passage]:
    """Transforme le référentiel en passages autonomes (chacun compréhensible seul).

    Chaque passage rappelle ses relations (bloc d'une compétence, métiers qui
    l'utilisent, compétences d'un métier) : le LLM n'a pas à les deviner.
    """
    jobs_using: dict[str, list[str]] = {c.competency_id: [] for c in reference.competencies}
    for job in reference.jobs:
        for cid in job.required_competencies:
            role = "cœur" if job.is_core(cid) else "complémentaire"
            jobs_using[cid].append(f"{job.title} ({role})")

    passages: list[Passage] = []
    for block in reference.blocks:
        names = ", ".join(c.name for c in reference.competencies_of_block(block.block_id))
        passages.append(Passage(block.block_id, "bloc", block.name,
                                f"Bloc {block.name} : {block.description} Compétences du bloc : {names}."))
    for comp in reference.competencies:
        block = reference.block(comp.block_id)
        used = "; ".join(jobs_using[comp.competency_id]) or "aucun métier du référentiel"
        passages.append(Passage(comp.competency_id, "compétence", comp.name,
                                f"Compétence {comp.name} (bloc {block.name}) : {comp.description} "
                                f"Mots-clés : {', '.join(comp.keywords)}. Métiers concernés : {used}."))
    for job in reference.jobs:
        core = ", ".join(reference.competency(c).name for c in job.core_competencies)
        secondary = ", ".join(reference.competency(c).name for c in job.secondary_competencies) or "aucune"
        passages.append(Passage(job.job_id, "métier", job.title,
                                f"Métier {job.title} : {job.description} Compétences cœur : {core}. "
                                f"Compétences complémentaires : {secondary}."))
    return passages


class ReferenceIndex:
    """Index vectoriel des passages du référentiel (FAISS, ou NumPy en repli)."""

    def __init__(self, reference: ReferenceData, encoder: TextEncoder) -> None:
        self.reference = reference
        self.encoder = encoder
        self.passages = build_passages(reference)
        self._by_id = {p.doc_id: p for p in self.passages}
        # Étape 1 : encodage des passages (vecteurs L2-normalisés par contrat de TextEncoder).
        self._vectors = np.ascontiguousarray(encoder.encode([p.text for p in self.passages]), dtype=np.float32)
        # Étape 2 : index exact par produit scalaire (= cosinus sur vecteurs normalisés).
        try:
            import faiss

            self._index = faiss.IndexFlatIP(self._vectors.shape[1])
            self._index.add(self._vectors)
            self.backend = "FAISS (IndexFlatIP)"
        except ImportError:  # pragma: no cover - dépend de l'environnement
            self._index = None
            self.backend = "NumPy (recherche exacte)"
        logger.info("Index RAG : %d passages, %s", len(self.passages), self.backend)

    def get(self, doc_id: str) -> Passage:
        return self._by_id[doc_id]

    def search(self, query: str, k: int = 5, kinds: set[str] | None = None) -> list[Retrieved]:
        """Les `k` passages les plus proches de la requête (filtrés par type si demandé)."""
        if not query.strip():
            return []
        q = np.ascontiguousarray(self.encoder.encode([query]), dtype=np.float32)
        n = len(self.passages)
        if self._index is not None:
            scores, idx = self._index.search(q, n)       # tri complet : le filtre par type vient après
            order, sims = idx[0], scores[0]
        else:
            sims_all = (self._vectors @ q[0])
            order = np.argsort(-sims_all)
            sims = sims_all[order]
        hits = []
        for i, s in zip(order, sims, strict=True):
            passage = self.passages[int(i)]
            if kinds and passage.kind not in kinds:
                continue
            hits.append(Retrieved(passage, float(s)))
            if len(hits) == k:
                break
        return hits
