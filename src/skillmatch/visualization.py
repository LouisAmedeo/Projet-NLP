"""Les graphiques Plotly : chaque fonction prend un résultat et renvoie une figure.

Elles ne dépendent pas de Streamlit, donc on les réutilise aussi dans le notebook.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .schemas import AnalysisResult, JobRecommendation, ReferenceData

STATUS_COLORS = {"acquise": "#2E9E6A", "partielle": "#E8A33D", "à développer": "#C9504B"}
ACCENT = "#3B6FD4"
MUTED = "#A9B4C6"
BLOCK_PALETTE = ["#3B6FD4", "#2E9E6A", "#E8A33D", "#C9504B", "#8E5CC4", "#1BA3B5", "#D46BA3", "#6B7A8F"]


def _layout(fig: go.Figure, height: int = 420, **kwargs) -> go.Figure:
    """Mise en page commune : marges sobres, titre aligné à gauche, police lisible sur téléphone."""
    margin = kwargs.pop("margin", dict(l=10, r=10, t=56, b=10))
    title = kwargs.pop("title", None)
    fig.update_layout(height=height, margin=margin, font=dict(size=13),
                      title=dict(text=title, x=0, xanchor="left", font=dict(size=15)) if title else None,
                      **kwargs)
    return fig


def _wrap(label: str, width: int = 14) -> str:
    """Coupe un libellé long sur plusieurs lignes (<br>) pour qu'il ne soit pas tronqué."""
    words, lines, current = label.split(), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    lines.append(current)
    return "<br>".join(lines)


def radar_block_coverage(result: AnalysisResult, reference: ReferenceData) -> go.Figure:
    """Radar : couverture de chaque bloc de compétences."""
    # On coupe les noms sur deux lignes, sinon les blocs à gauche et à droite sont tronqués.
    names = [_wrap(b.name, 16) for b in reference.blocks]
    values = [result.block_coverage[b.block_id] * 100 for b in reference.blocks]
    fig = go.Figure(go.Scatterpolar(
        r=values + values[:1], theta=names + names[:1], fill="toself",
        line=dict(color=ACCENT), fillcolor="rgba(59,111,212,0.25)",
        hovertemplate="%{theta}<br>Couverture : %{r:.0f} %<extra></extra>",
    ))
    fig.update_polars(radialaxis=dict(range=[0, 100], ticksuffix=" %", tickfont=dict(size=10), angle=90),
                      angularaxis=dict(tickfont=dict(size=11)))
    return _layout(fig, height=440, title="Couverture par bloc de compétences", showlegend=False,
                   margin=dict(l=80, r=80, t=70, b=40))


def bar_job_ranking(result: AnalysisResult, top_k: int = 3) -> go.Figure:
    """Barres : score de chaque métier, le top 3 est mis en couleur."""
    # Plotly dessine de bas en haut, donc on inverse pour avoir le meilleur en haut.
    ranking = list(reversed(result.ranking))
    n = len(ranking)
    colors = [ACCENT if i >= n - top_k else MUTED for i in range(n)]
    custom = [[r.coverage * 100, (r.interest or 0) * 100 if r.interest is not None else float("nan")]
              for r in ranking]
    fig = go.Figure(go.Bar(
        x=[r.score * 100 for r in ranking], y=[r.title for r in ranking], orientation="h",
        marker_color=colors, customdata=custom,
        text=[f"{r.score:.0%}" for r in ranking], textposition="outside",
        hovertemplate="<b>%{y}</b><br>Score : %{x:.0f} %<br>Couverture : %{customdata[0]:.0f} %"
                      "<br>Affinité : %{customdata[1]:.0f} %<extra></extra>",
    ))
    fig.update_xaxes(range=[0, 105], ticksuffix=" %")
    return _layout(fig, height=max(320, 32 * n), title="Score d'adéquation par métier")


def bar_job_competencies(rec: JobRecommendation, result: AnalysisResult, reference: ReferenceData) -> go.Figure:
    """Détail d'un métier : score de chaque compétence demandée, avec une couleur selon le statut."""
    job = reference.job(rec.job_id)
    comp_ids = list(job.required_competencies)
    scores = [result.competency_scores[c] for c in comp_ids]
    labels = [f"{'★ ' if job.is_core(c) else ''}{reference.competency(c).name}" for c in comp_ids]
    fig = go.Figure(go.Bar(
        x=[s.score * 100 for s in scores], y=labels, orientation="h",
        marker_color=[STATUS_COLORS[s.status] for s in scores],
        customdata=[[s.semantic * 100, s.declared * 100, s.status] for s in scores],
        hovertemplate="<b>%{y}</b><br>Score : %{x:.0f} %<br>Sémantique : %{customdata[0]:.0f} %"
                      "<br>Déclaratif : %{customdata[1]:.0f} %<br>Statut : %{customdata[2]}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 100], ticksuffix=" %")
    return _layout(fig, height=max(260, 34 * len(comp_ids) + 60),
                   title="Compétences requises (★ = cœur)")


def similarity_heatmap(result: AnalysisResult, reference: ReferenceData, max_competencies: int = 12) -> go.Figure:
    """Carte de similarité : les compétences (lignes) contre les phrases de la personne (colonnes P1, P2...).

    C'est le graphique qui montre d'où viennent les scores : chaque case est le
    cosinus entre une vraie phrase de la personne et la description d'une compétence.
    Les compétences sont en lignes (noms horizontaux, lisibles sur téléphone) et
    les phrases sont numérotées en colonnes ; la phrase complète s'affiche au survol.
    """
    if not result.evidence:
        return _layout(go.Figure(), title="Aucune phrase à analyser")
    sim = result.similarity_matrix
    comp_ids = [c.competency_id for c in reference.competencies]
    # On garde seulement les compétences les plus proches (sinon c'est illisible), de la plus proche à la moins proche.
    order = np.argsort(-sim.max(axis=0))[:max_competencies]
    z = sim[:, order].T                                   # (compétences, phrases)
    y = [reference.competency(comp_ids[i]).name for i in order]
    x = [f"P{k + 1}" for k in range(len(result.evidence))]
    sentences = [e.text for e in result.evidence]
    custom = [[sentences[k] for k in range(len(x))] for _ in y]
    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=y, customdata=custom, colorscale="Blues", zmin=0, zmax=max(0.8, float(z.max())),
        colorbar=dict(title="cos", thickness=12),
        text=np.round(z, 2), texttemplate="%{text:.2f}" if len(x) <= 10 else None, textfont=dict(size=10),
        hovertemplate="<b>%{y}</b><br>%{x} : %{customdata}<br>Cosinus : %{z:.2f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
    fig.update_xaxes(side="top")
    return _layout(fig, height=max(360, 30 * len(y) + 120), title="Carte de similarité compétences × phrases",
                   margin=dict(l=10, r=10, t=80, b=10))


def semantic_map(result: AnalysisResult, reference: ReferenceData, competency_embeddings: np.ndarray) -> go.Figure:
    """Carte 2D (ACP) des compétences et des phrases de la personne.

    Les compétences d'un même bloc se regroupent. En regardant où tombent les
    phrases de la personne, on voit dans quelles zones se trouve son profil.
    """
    from sklearn.decomposition import PCA

    has_evidence = result.evidence_embeddings.shape[0] > 0
    stacked = (np.vstack([competency_embeddings, result.evidence_embeddings])
               if has_evidence else competency_embeddings)
    coords = PCA(n_components=2, random_state=0).fit_transform(stacked)
    comp_xy, user_xy = coords[: len(competency_embeddings)], coords[len(competency_embeddings):]

    fig = go.Figure()
    for i, block in enumerate(reference.blocks):
        idx = [k for k, c in enumerate(reference.competencies) if c.block_id == block.block_id]
        fig.add_trace(go.Scatter(
            x=comp_xy[idx, 0], y=comp_xy[idx, 1], mode="markers", name=block.name,
            marker=dict(size=11, color=BLOCK_PALETTE[i % len(BLOCK_PALETTE)], opacity=0.85),
            text=[reference.competencies[k].name for k in idx],
            hovertemplate="%{text}<extra>" + block.name + "</extra>",
        ))
    if has_evidence:
        fig.add_trace(go.Scatter(
            x=user_xy[:, 0], y=user_xy[:, 1], mode="markers", name="Vos phrases",
            marker=dict(size=13, symbol="star", color="#111", line=dict(width=1, color="white")),
            text=[e.text for e in result.evidence],
            hovertemplate="%{text}<extra>Votre réponse</extra>",
        ))
    fig.update_xaxes(showticklabels=False, title="Composante 1")
    fig.update_yaxes(showticklabels=False, title="Composante 2")
    return _layout(fig, height=520, title="Carte sémantique (ACP des embeddings)",
                   legend=dict(orientation="h", y=-0.12))
