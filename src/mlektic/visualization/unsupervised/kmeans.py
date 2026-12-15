r"""K-Means as Lloyd's algorithm: alternate assignment and update steps.

Every step lowers the inertia

.. math::

    J=\sum_{i=1}^{n}\lVert x_i-\mu_{c_i}\rVert^2 :

the assignment step moves each point to its nearest centre (the Voronoi cell
it lies in), the update step moves each centre to the mean of its points.
The replay starts where scikit-learn starts (the same k-means++ seeding with
the estimator's ``random_state``, or its explicit ``init`` array), so with
``n_init=1`` and an integer seed it reproduces the fit exactly; otherwise the
estimator's own centres are drawn for comparison and the figure says whether
the replay reached them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import (
    UNASSIGNED_COLOR,
    annotation_rows,
    closed,
    color,
    finish_layout,
    fmt,
    match_centres,
    padded_box,
    record,
    rgba,
    voronoi_cells,
)

KMEANS_META_KEY = "mlektic_kmeans"


@dataclass
class LloydStep:
    """One half-step of Lloyd's algorithm."""

    kind: str  # "start", "assign", or "update"
    centres: np.ndarray
    labels: np.ndarray | None
    inertia: float | None
    changed: int = 0
    shift: float = 0.0


@dataclass
class LloydRun:
    """Every half-step of one replay."""

    steps: list[LloydStep]
    converged: bool
    empty_clusters: int
    seeding: str


def initial_centres(estimator: Any, X: np.ndarray, random_state: Any) -> tuple[np.ndarray, str]:
    """Where scikit-learn's Lloyd iterations start for this estimator."""
    k = int(estimator.n_clusters)
    init = estimator.init
    if isinstance(init, str) and init == "k-means++":
        from sklearn.cluster import kmeans_plusplus

        centres, _ = kmeans_plusplus(X, k, random_state=random_state)
        return centres, "k-means++"
    if isinstance(init, str) and init == "random":
        rng = np.random.RandomState(random_state) if not isinstance(random_state, np.random.RandomState) else random_state
        return X[rng.permutation(X.shape[0])[:k]].copy(), "random rows"
    if callable(init):
        raise ValueError("visualize_kmeans cannot replay a callable init; pass init= the starting centres.")
    centres = np.asarray(init, dtype=float)
    if centres.shape != (k, X.shape[1]):
        raise ValueError("The estimator's init array must have one row per cluster.")
    return centres.copy(), "init array"


def lloyd(X: np.ndarray, centres: np.ndarray, *, max_iter: int, tol: float, seeding: str) -> LloydRun:
    """Lloyd's algorithm with scikit-learn's stopping rules, recording every half-step."""
    tol_abs = tol * float(np.mean(np.var(X, axis=0)))
    steps = [LloydStep("start", centres.copy(), None, None)]
    labels = None
    converged = False
    empty = 0
    for _ in range(max_iter):
        distances = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        new_labels = distances.argmin(axis=1)
        changed = X.shape[0] if labels is None else int(np.sum(new_labels != labels))
        inertia = float(distances[np.arange(X.shape[0]), new_labels].sum())
        steps.append(LloydStep("assign", centres.copy(), new_labels, inertia, changed=changed))
        if labels is not None and changed == 0:
            converged = True
            break
        labels = new_labels
        updated = centres.copy()
        for k in range(len(centres)):
            members = X[labels == k]
            if len(members):
                updated[k] = members.mean(axis=0)
            else:
                empty += 1
        shift = float(np.sum((updated - centres) ** 2))
        centres = updated
        inertia = float(((X - centres[labels]) ** 2).sum())
        steps.append(LloydStep("update", centres.copy(), labels, inertia, shift=float(np.sqrt(shift))))
        if shift <= tol_abs:
            converged = True
            break
    return LloydRun(steps=steps, converged=converged, empty_clusters=empty, seeding=seeding)


def build_kmeans_figure(
    run: LloydRun,
    X: np.ndarray,
    *,
    estimator_centres: np.ndarray,
    feature_names: list[str],
    title: str,
    dec: int = 3,
    frame_duration: int = 500,
    theme: str | None = None,
) -> go.Figure:
    """Voronoi cells, points by cluster, moving centres, and the inertia per half-step."""
    k = len(estimator_centres)
    final = run.steps[-1].centres
    order, distance = match_centres(final, estimator_centres)
    scale = float(np.max(np.ptp(X, axis=0)))
    matches = distance <= 1e-6 * max(scale, 1.0)
    box = padded_box(np.vstack([X, *[step.centres for step in run.steps]]))
    inertias = [step.inertia for step in run.steps]
    step_x = list(range(len(run.steps)))

    def cells(step: LloydStep) -> list[go.Scatter]:
        traces = []
        for index, cell in enumerate(voronoi_cells(step.centres, box)):
            xs, ys = closed(cell)
            traces.append(
                go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=rgba(color(index), 0.10),
                           line=dict(color=rgba(color(index), 0.55), width=1), hoverinfo="skip",
                           showlegend=False, name=f"Cell {index + 1}", uid=f"KMEANS_CELL_{index}")
            )
        return traces

    def clusters(step: LloydStep) -> list[go.Scatter]:
        traces = []
        for index in range(k):
            members = X[step.labels == index] if step.labels is not None else X[:0]
            traces.append(
                go.Scatter(x=members[:, 0].tolist() or [None], y=members[:, 1].tolist() or [None], mode="markers",
                           marker=dict(size=7, color=color(index), line=dict(color="rgba(0,0,0,0.35)", width=0.6)),
                           name=f"Cluster {index + 1}", legendgroup=f"cluster{index}",
                           hovertemplate=f"cluster {index + 1}<br>(%{{x:.3f}}, %{{y:.3f}})<extra></extra>",
                           uid=f"KMEANS_POINTS_{index}")
            )
        unassigned = X if step.labels is None else X[:0]
        traces.append(
            go.Scatter(x=unassigned[:, 0].tolist() or [None], y=unassigned[:, 1].tolist() or [None], mode="markers",
                       marker=dict(size=7, color=UNASSIGNED_COLOR), name="Unassigned",
                       hovertemplate="(%{x:.3f}, %{y:.3f})<extra></extra>", uid="KMEANS_UNASSIGNED")
        )
        return traces

    def trails(upto: int) -> go.Scatter:
        xs, ys = [], []
        history = np.array([step.centres for step in run.steps[: upto + 1]])
        for index in range(k):
            xs += history[:, index, 0].tolist() + [None]
            ys += history[:, index, 1].tolist() + [None]
        return go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(160,160,160,0.8)", width=1.5, dash="dot"),
                          hoverinfo="skip", name="Centre paths", uid="KMEANS_TRAILS")

    def centres_trace(step: LloydStep) -> go.Scatter:
        return go.Scatter(
            x=step.centres[:, 0], y=step.centres[:, 1], mode="markers", name="Centres μₖ",
            marker=dict(symbol="x", size=15, color=[color(i) for i in range(k)], line=dict(color="#111111", width=1.5)),
            hovertemplate="μ=(%{x:.3f}, %{y:.3f})<extra></extra>", uid="KMEANS_CENTRES",
        )

    def inertia_line(upto: int) -> go.Scatter:
        xs = [s for s in step_x[1 : upto + 1]]
        ys = [inertias[s] for s in xs]
        return go.Scatter(x=xs or [None], y=ys or [None], mode="lines+markers", name="Inertia J",
                          line=dict(width=2.5), marker=dict(size=7, symbol=[
                              "circle" if run.steps[s].kind == "assign" else "diamond" for s in xs] or "circle"),
                          xaxis="x2", yaxis="y2", hovertemplate="step %{x}<br>J=%{y:.4f}<extra></extra>",
                          uid="LOSS_LINE")

    def state_text(s: int) -> str:
        step = run.steps[s]
        if step.kind == "start":
            return rf"$\text{{start ({run.seeding}): }}\ k={k}\ \text{{centres}}$"
        iteration = (s + 1) // 2
        if step.kind == "assign":
            moved = (
                r"\text{every point assigned}" if iteration == 1 else rf"{step.changed}\ \text{{points changed cluster}}"
            )
            return rf"$t={iteration},\ \text{{assignment}}:\quad {moved},\quad J={fmt(step.inertia, dec)}$"
        return (
            rf"$t={iteration},\ \text{{update}}:\quad \lVert\Delta\mu\rVert={fmt(step.shift, dec)},\quad "
            rf"J={fmt(step.inertia, dec)}$"
        )

    equations = [
        r"$J=\sum_{i=1}^{n}\lVert x_i-\mu_{c_i}\rVert^2$",
        r"$\text{assign: } c_i=\arg\min_k\lVert x_i-\mu_k\rVert^2 \qquad "
        r"\text{update: } \mu_k=\frac{1}{|C_k|}\sum_{i\in C_k}x_i$",
    ]

    fig = go.Figure()
    for trace in cells(run.steps[0]):
        fig.add_trace(trace)
    for trace in clusters(run.steps[0]):
        fig.add_trace(trace)
    fig.add_trace(trails(0))
    fig.add_trace(centres_trace(run.steps[0]))
    fig.add_trace(
        go.Scatter(x=estimator_centres[:, 0], y=estimator_centres[:, 1], mode="markers", name="Fitted centres",
                   marker=dict(symbol="circle-open", size=20, color="#ffd166", line=dict(width=2.5)),
                   hovertemplate="fitted μ=(%{x:.3f}, %{y:.3f})<extra></extra>", uid="KMEANS_FITTED")
    )
    fig.add_trace(inertia_line(0))
    animated = list(range(k)) + list(range(k, 2 * k + 1)) + [2 * k + 1, 2 * k + 2, 2 * k + 4]

    names, labels = [], []
    frames = []
    for s, step in enumerate(run.steps):
        name = str(s)
        label = "0" if step.kind == "start" else f"{(s + 1) // 2}{'a' if step.kind == 'assign' else 'u'}"
        names.append(name)
        labels.append(label)
        frames.append(
            go.Frame(
                name=name,
                data=[*cells(step), *clusters(step), trails(s), centres_trace(step), inertia_line(s)],
                traces=animated,
                layout=go.Layout(annotations=annotation_rows([*equations, state_text(s)], theme=theme)),
            )
        )
    fig.frames = frames
    finite = [value for value in inertias if value is not None]
    span = max(finite) - min(finite) if finite else 1.0
    iterations = (len(run.steps) - 1 + 1) // 2
    subtitle = (
        f"Lloyd's algorithm replayed from the {run.seeding} start · {iterations} iterations · "
        + ("reaches the estimator's centres" if matches else "ends at different centres than the estimator")
        + " · a = assignment, u = update"
    )
    finish_layout(
        fig,
        title=title,
        subtitle=subtitle,
        annotations=[*equations, state_text(0)],
        frame_names=names,
        slider_labels=labels,
        slider_prefix="Step: ",
        frame_duration=frame_duration,
        feature_names=feature_names,
        left_ranges=box,
        right_axes={
            "x": dict(title="step (● assignment, ◆ update)", range=[0.5, len(run.steps) - 0.5], dtick=1 if len(run.steps) <= 24 else None),
            "y": dict(title="inertia J", range=[min(finite) - 0.08 * span, max(finite) + 0.08 * span] if finite else None),
        },
        theme=theme,
    )
    record(
        fig,
        KMEANS_META_KEY,
        {
            "replay": "Lloyd iterations from scikit-learn's starting centres",
            "seeding": run.seeding,
            "iterations": iterations,
            "steps": [step.kind for step in run.steps],
            "inertia": [value for value in inertias],
            "converged": bool(run.converged),
            "empty_clusters": int(run.empty_clusters),
            "final_centres": final.tolist(),
            "estimator_centres": estimator_centres.tolist(),
            "estimator_order": order.tolist(),
            "max_distance_to_estimator": distance,
            "matches_estimator": bool(matches),
        },
    )
    return fig


__all__ = ["KMEANS_META_KEY", "LloydRun", "LloydStep", "build_kmeans_figure", "initial_centres", "lloyd"]
