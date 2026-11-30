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


ZONES = [(0, 35, "à développer", "#C9504B"), (35, 60, "partielle", "#E8A33D"), (60, 100, "acquise", "#2E9E6A")]


def bar_job_competencies(rec: JobRecommendation, result: AnalysisResult, reference: ReferenceData) -> go.Figure:
    """Détail d'un métier : score de chaque compétence demandée, lisible sans légende externe.

    * compétences cœur d'abord (en gras), puis complémentaires, chacune triée par score ;
    * la valeur est écrite au bout de chaque barre (y compris 0 %) ;
    * les zones « à développer / partielle / acquise » sont dessinées en fond, avec leur nom :
      la couleur d'une barre se comprend sans légende séparée.
    """
    job = reference.job(rec.job_id)
    score = lambda c: result.competency_scores[c].score  # noqa: E731
    core = sorted(job.core_competencies, key=score, reverse=True)
    secondary = sorted(job.secondary_competencies, key=score, reverse=True)
    comp_ids = core + secondary
    scores = [result.competency_scores[c] for c in comp_ids]
    names = [reference.competency(c).name for c in comp_ids]
    ticks = [f"<b>{_wrap(n, 34)}</b>" if job.is_core(c) else _wrap(n, 34) for c, n in zip(comp_ids, names)]

    fig = go.Figure()
    # Fond : zones de statut (très légères) et leur nom en haut du graphique.
    for x0, x1, label, color in ZONES:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=0.07, line_width=0, layer="below")
        fig.add_annotation(x=(x0 + x1) / 2, y=1.0, yref="paper", yanchor="bottom", text=label, showarrow=False,
                           font=dict(size=11, color=color))
    fig.add_trace(go.Bar(
        x=[s.score * 100 for s in scores], y=ticks, orientation="h",
        marker=dict(color=[STATUS_COLORS[s.status] for s in scores], line=dict(width=0)),
        text=[f"{s.score:.0%}" for s in scores], textposition="outside", cliponaxis=False,
        textfont=dict(size=12),
        customdata=[[n, s.semantic * 100, s.declared * 100, s.status] for n, s in zip(names, scores)],
        hovertemplate="<b>%{customdata[0]}</b><br>Score : %{x:.0f} % (%{customdata[3]})"
                      "<br>dont preuve dans vos phrases : %{customdata[1]:.0f} %"
                      "<br>dont réponses déclaratives : %{customdata[2]:.0f} %<extra></extra>",
    ))
    # Séparation visuelle entre compétences cœur et complémentaires.
    if core and secondary:
        fig.add_hline(y=len(core) - 0.5, line=dict(color="rgba(128,128,128,.45)", width=1, dash="dot"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=12))
    fig.update_xaxes(range=[0, 112], tickvals=[0, 35, 60, 100], ticktext=["0 %", "35 %", "60 %", "100 %"],
                     showgrid=False, tickfont=dict(size=11))
    return _layout(fig, height=max(280, 38 * len(comp_ids) + 90), bargap=0.35,
                   title="Compétences requises pour ce métier",
                   margin=dict(l=10, r=10, t=78, b=10), plot_bgcolor="rgba(0,0,0,0)")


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


def radial_positions(vectors: np.ndarray, anchors: np.ndarray, anchor_xy: np.ndarray,
                     temperature: float = 0.05) -> np.ndarray:
    """Projection radiale (RadViz) : chaque vecteur est placé au barycentre des ancres (domaines),
    pondéré par softmax(cosinus / température). Plus un texte est proche d'un domaine, plus il en est près.
    """
    if vectors.size == 0:
        return np.zeros((0, 2))
    sims = vectors @ anchors.T                              # cosinus (vecteurs normalisés)
    weights = np.exp((sims - sims.max(axis=1, keepdims=True)) / temperature)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ anchor_xy


def semantic_map(result: AnalysisResult, reference: ReferenceData, competency_embeddings: np.ndarray) -> go.Figure:
    """Carte du sens : vers quels domaines de compétences « tirent » les phrases de la personne.

    Les 8 domaines sont placés à intervalles réguliers sur un cercle. Chaque texte
    (compétence du référentiel ou phrase de la personne) est attiré vers les domaines
    dont il est sémantiquement proche : on calcule son cosinus avec le centre de chaque
    domaine (moyenne des embeddings de ses compétences), puis on le place au barycentre
    des domaines pondéré par ces similarités (projection radiale, ou « RadViz »).

    Lecture : près d'un domaine = parle de ce domaine ; au centre = phrase générale ou
    qui mélange plusieurs domaines. Contrairement à une ACP, les domaines ne se
    chevauchent jamais et la position s'explique directement par les similarités.
    """
    blocks = list(reference.blocks)
    block_index = {b.block_id: i for i, b in enumerate(blocks)}
    color = [BLOCK_PALETTE[i % len(BLOCK_PALETTE)] for i in range(len(blocks))]

    # 1. Ancres : centre sémantique de chaque domaine (normalisé), placé sur le cercle unité.
    centroids = np.vstack([competency_embeddings[[k for k, c in enumerate(reference.competencies)
                                                  if c.block_id == b.block_id]].mean(axis=0) for b in blocks])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    angles = np.pi / 2 - 2 * np.pi * np.arange(len(blocks)) / len(blocks)
    anchor_xy = np.column_stack([np.cos(angles), np.sin(angles)])

    comp_xy = radial_positions(competency_embeddings, centroids, anchor_xy)
    has_evidence = result.evidence_embeddings.shape[0] > 0
    user_xy = radial_positions(result.evidence_embeddings, centroids, anchor_xy)

    fig = go.Figure()
    # 2. Fond : cercle guide, rayons vers chaque domaine et nom du domaine à l'extérieur.
    fig.add_shape(type="circle", x0=-1, x1=1, y0=-1, y1=1, line=dict(color="rgba(128,128,128,.35)", width=1),
                  layer="below")
    for i, block in enumerate(blocks):
        (x, y) = anchor_xy[i]
        fig.add_shape(type="line", x0=0, y0=0, x1=x, y1=y, layer="below",
                      line=dict(color="rgba(128,128,128,.18)", width=1, dash="dot"))
        # Libellé à l'extérieur, ancré du côté opposé au cercle : il ne recouvre jamais le point du domaine.
        xanchor = "left" if x > 0.3 else ("right" if x < -0.3 else "center")
        yanchor = "bottom" if y > 0.3 else ("top" if y < -0.3 else "middle")
        fig.add_annotation(x=x * 1.09, y=y * 1.09, text=f"<b>{_wrap(block.name, 16)}</b>", showarrow=False,
                           xanchor=xanchor, yanchor=yanchor, font=dict(size=12, color=color[i]))
    fig.add_trace(go.Scatter(
        x=anchor_xy[:, 0], y=anchor_xy[:, 1], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(size=16, color=color, line=dict(width=2, color="white"))))

    # 3. Les 40 compétences du référentiel, discrètes (couleur de leur domaine, nom au survol).
    fig.add_trace(go.Scatter(
        x=comp_xy[:, 0], y=comp_xy[:, 1], mode="markers", name="Compétence du référentiel",
        marker=dict(size=7, color=[color[block_index[c.block_id]] for c in reference.competencies], opacity=0.45),
        text=[c.name for c in reference.competencies],
        hovertemplate="%{text}<extra>compétence</extra>"))

    if has_evidence:
        # 4. Vos phrases, numérotées comme dans la carte de similarité ; le survol donne la phrase
        #    et la compétence qu'elle démontre le mieux (vrai cosinus).
        best = result.similarity_matrix.argmax(axis=1)
        best_cos = result.similarity_matrix.max(axis=1)
        fig.add_trace(go.Scatter(
            x=user_xy[:, 0], y=user_xy[:, 1], mode="markers+text", name="Vos phrases (P1, P2…)",
            marker=dict(size=13, color="#1F2937", line=dict(width=1.5, color="white")),
            text=[f"P{k + 1}" for k in range(len(result.evidence))], textposition="top center",
            textfont=dict(size=12, color="#1F2937"),
            customdata=[[e.text, reference.competencies[j].name, c]
                        for e, j, c in zip(result.evidence, best, best_cos)],
            hovertemplate=("<b>%{text}</b> « %{customdata[0]} »<br>"
                           "Compétence la plus proche : %{customdata[1]} (cosinus %{customdata[2]:.2f})"
                           "<extra></extra>")))
        # 5. Votre profil : position de la moyenne de vos phrases.
        profile = radial_positions(result.evidence_embeddings.mean(axis=0, keepdims=True)
                                   / np.linalg.norm(result.evidence_embeddings.mean(axis=0)), centroids, anchor_xy)
        fig.add_trace(go.Scatter(
            x=profile[:, 0], y=profile[:, 1], mode="markers", name="Votre profil",
            marker=dict(size=22, symbol="diamond", color=ACCENT, line=dict(width=2, color="white")),
            hovertemplate="Position moyenne de vos phrases<extra></extra>"))
        # Étiquette déportée vers le centre du cercle (flèche) : elle ne masque pas les phrases voisines.
        px, py = profile[0]
        norm = max(float(np.hypot(px, py)), 1e-6)
        fig.add_annotation(x=px, y=py, ax=-px / norm * 70, ay=py / norm * 55 + 10, text="<b>Votre profil</b>",
                           showarrow=True, arrowhead=0, arrowcolor=ACCENT, font=dict(size=13, color=ACCENT),
                           bgcolor="rgba(255,255,255,.85)", bordercolor=ACCENT, borderwidth=1, borderpad=3)

    fig.update_xaxes(visible=False, range=[-1.7, 1.7])
    fig.update_yaxes(visible=False, range=[-1.4, 1.4], scaleanchor="x", scaleratio=1)
    return _layout(fig, height=700, title="Carte du sens : vers quels domaines tirent vos phrases",
                   legend=dict(orientation="h", y=-0.02, x=0), plot_bgcolor="rgba(0,0,0,0)")
