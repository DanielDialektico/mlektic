r"""UMAP's optimisation of a two-dimensional embedding, reimplemented.

UMAP (McInnes, Healy and Melville, 2018) builds a weighted k-nearest-neighbour
graph: :math:`w_{j|i}=\exp(-(d_{ij}-\rho_i)/\sigma_i)`, with :math:`\rho_i` the
distance to the nearest neighbour and :math:`\sigma_i` set so each row sums to
:math:`\log_2 k`, symmetrised as :math:`w_{ij}=w_{j|i}+w_{i|j}-w_{j|i}w_{i|j}`.
In the plane it uses :math:`v_{ij}=(1+a\lVert y_i-y_j\rVert^{2b})^{-1}`, with
:math:`a,b` fitted to ``min_dist``, and minimises the fuzzy-set cross-entropy
by stochastic gradient descent: graph edges pull their endpoints together,
randomly drawn pairs push apart.

``umap-learn`` does not expose intermediate embeddings either, and the lesson
does not depend on it: it runs its own UMAP, starting from the spectral
embedding of the graph, and processes each epoch's edges in small shuffled
batches instead of one at a time.  The figure says so.

The right panel tracks neighbour preservation (the share of each point's
:math:`k` input neighbours among its :math:`k` nearest points in the plane)
rather than the cross-entropy: with negative sampling UMAP does not descend
the exact cross-entropy (Damrich and Hamprecht, 2021), which can rise while
the embedding improves.  The exact value is recorded in ``layout.meta``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import annotation_rows, finish_layout, fmt, record
from .embedding import _coloured_points, _standardised

UMAP_META_KEY = "mlektic_umap"
NEGATIVE_SAMPLES = 5


def curve_parameters(min_dist: float, spread: float = 1.0) -> tuple[float, float]:
    """``a`` and ``b`` of ``1/(1 + a d^{2b})`` fitted to UMAP's target curve for ``min_dist``."""
    from scipy.optimize import curve_fit

    distance = np.linspace(0, spread * 3, 300)
    target = np.where(distance < min_dist, 1.0, np.exp(-(distance - min_dist) / spread))
    (a, b), _ = curve_fit(lambda d, a, b: 1.0 / (1.0 + a * d ** (2 * b)), distance, target)
    return float(a), float(b)


def fuzzy_graph(X: np.ndarray, n_neighbors: int) -> tuple[Any, np.ndarray]:
    """The symmetric fuzzy k-nearest-neighbour graph as a sparse matrix, and each row's neighbours."""
    from scipy.sparse import coo_matrix
    from sklearn.neighbors import NearestNeighbors

    n = len(X)
    distances, neighbours = NearestNeighbors(n_neighbors=n_neighbors).fit(X).kneighbors(X)
    distances, neighbours = distances[:, 1:], neighbours[:, 1:]
    target = np.log2(n_neighbors)
    rows, cols, vals = [], [], []
    for i in range(n):
        d = distances[i]
        positive = d[d > 0]
        rho = float(positive.min()) if positive.size else 0.0
        low, high, sigma = 0.0, np.inf, 1.0
        for _ in range(64):
            total = float(np.sum(np.exp(-np.maximum(d - rho, 0.0) / sigma)))
            if abs(total - target) < 1e-5:
                break
            if total > target:
                high = sigma
                sigma = (low + high) / 2
            else:
                low = sigma
                sigma = sigma * 2 if high == np.inf else (low + high) / 2
        rows.extend([i] * len(d))
        cols.extend(neighbours[i].tolist())
        vals.extend(np.exp(-np.maximum(d - rho, 0.0) / sigma).tolist())
    directed = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    transpose = directed.T
    return (directed + transpose - directed.multiply(transpose)).tocoo(), neighbours


def _cross_entropy(weights: np.ndarray, Y: np.ndarray, a: float, b: float) -> float:
    squared = np.square(Y[:, None, :] - Y[None, :, :]).sum(axis=2)
    v = np.clip(1.0 / (1.0 + a * squared**b), 1e-12, 1 - 1e-12)
    upper = np.triu_indices(len(Y), k=1)
    w, v = weights[upper], v[upper]
    attract = np.where(w > 0, w * np.log(np.maximum(w, 1e-12) / v), 0.0)
    repel = np.where(w < 1, (1 - w) * np.log(np.maximum(1 - w, 1e-12) / (1 - v)), 0.0)
    return float(np.sum(attract + repel))


def preservation(Y: np.ndarray, neighbours: np.ndarray) -> float:
    """Mean share of each point's input neighbours that are among its nearest points in ``Y``."""
    from sklearn.neighbors import NearestNeighbors

    k = neighbours.shape[1]
    found = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(found.tolist(), neighbours.tolist())]))


def _sgd_step(Y: np.ndarray, h: np.ndarray, t: np.ndarray, a: float, b: float, alpha: float,
              rng: np.random.Generator) -> np.ndarray:
    """One batch of UMAP updates: edges attract both ends, random pairs repel the head."""
    update = np.zeros_like(Y)
    diff = Y[h] - Y[t]
    squared = np.sum(diff**2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        coefficient = np.where(squared > 0, -2 * a * b * squared ** (b - 1) / (1 + a * squared**b), 0.0)
    pull = np.clip(coefficient[:, None] * diff, -4, 4) * alpha
    np.add.at(update, h, pull)
    np.add.at(update, t, -pull)
    source = np.repeat(h, NEGATIVE_SAMPLES)
    others = rng.integers(0, len(Y), size=source.size)
    diff = Y[source] - Y[others]
    squared = np.sum(diff**2, axis=1)
    coefficient = np.where(squared > 0, 2 * b / ((0.001 + squared) * (1 + a * squared**b)), 0.0)
    push = np.where(coefficient[:, None] > 0, np.clip(coefficient[:, None] * diff, -4, 4), 0.0) * alpha
    np.add.at(update, source, push)
    return Y + update


def run_umap(
    X: np.ndarray,
    *,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    epochs: int = 200,
    random_state: int | None = 0,
    snapshots: int = 40,
) -> dict[str, Any]:
    """Embeddings and fuzzy cross-entropy at geometrically spaced epochs."""
    from sklearn.manifold import spectral_embedding

    rng = np.random.default_rng(random_state)
    n = len(X)
    graph, neighbours = fuzzy_graph(X, n_neighbors)
    a, b = curve_parameters(min_dist)
    dense = graph.toarray()
    Y = spectral_embedding(graph.tocsr(), n_components=2, random_state=random_state, drop_first=True)
    Y = 10.0 * (Y - Y.min(axis=0)) / np.maximum(np.ptp(Y, axis=0), 1e-12)
    Y = Y + rng.normal(0, 1e-4, Y.shape)
    head, tail, weight = graph.row, graph.col, graph.data
    keep = weight >= weight.max() / epochs
    head, tail, weight = head[keep], tail[keep], weight[keep]
    per_sample = weight.max() / weight
    next_epoch = per_sample.copy()
    shown = set(np.unique(np.round(np.geomspace(1, epochs, snapshots)).astype(int)).tolist()) | {0}
    frames, losses, steps = [Y.copy()], [_cross_entropy(dense, Y, a, b)], [0]
    kept = [preservation(Y, neighbours)]
    batch = max(32, n // 4)
    for epoch in range(1, epochs + 1):
        alpha = 1.0 - (epoch - 1) / epochs
        due = np.flatnonzero(next_epoch <= epoch)
        # Small shuffled batches, so a point rarely sums many clipped steps at once (UMAP itself is sequential).
        for chunk in np.array_split(rng.permutation(due), max(1, int(np.ceil(len(due) / batch)))):
            Y = _sgd_step(Y, head[chunk], tail[chunk], a, b, alpha, rng)
        due = next_epoch <= epoch
        next_epoch[due] += per_sample[due]
        if epoch in shown:
            frames.append(Y.copy())
            losses.append(_cross_entropy(dense, Y, a, b))
            kept.append(preservation(Y, neighbours))
            steps.append(epoch)
    return {"frames": frames, "loss": losses, "preservation": kept, "steps": steps, "a": a, "b": b,
            "edges": int(len(head))}


def build_umap_figure(
    run: dict[str, Any],
    labels: np.ndarray | None,
    *,
    n_neighbors: int,
    min_dist: float,
    title: str,
    dec: int = 3,
    frame_duration: int = 150,
    theme: str | None = None,
) -> go.Figure:
    """The embedding at selected epochs (left) and the fuzzy cross-entropy (right)."""
    classes = [] if labels is None else list(np.unique(labels))
    shown = [_standardised(Y) for Y in run["frames"]]
    reach = float(max(np.abs(Y).max() for Y in shown)) * 1.08
    steps, loss, kept = run["steps"], run["loss"], run["preservation"]
    fig = go.Figure()
    for trace in _coloured_points(shown[0], labels, classes, "UMAP_POINTS"):
        fig.add_trace(trace)
    points = len(fig.data)

    def right(t: int) -> list[go.Scatter]:
        return [go.Scatter(x=steps[: t + 1], y=kept[: t + 1], mode="lines+markers",
                           name="Neighbours kept", line=dict(color="#00cc96", width=2.5),
                           xaxis="x2", yaxis="y2", hovertemplate="epoch %{x}<br>preserved=%{y:.3f}<extra></extra>",
                           uid="UMAP_PRESERVATION")]

    for trace in right(0):
        fig.add_trace(trace)
    animated = [*range(points), points]
    a, b = run["a"], run["b"]
    equations = [
        r"$w_{j|i}=e^{-(d_{ij}-\rho_i)/\sigma_i}\ (\sum_j w_{j|i}=\log_2 k),\ \ "
        r"w_{ij}=w_{j|i}+w_{i|j}-w_{j|i}w_{i|j};\qquad v_{ij}=\frac{1}{1+a\lVert y_i-y_j\rVert^{2b}}$",
        rf"$CE=\sum_{{i<j}}w_{{ij}}\log\frac{{w_{{ij}}}}{{v_{{ij}}}}+(1-w_{{ij}})\log\frac{{1-w_{{ij}}}}{{1-v_{{ij}}}}"
        rf"\qquad a={fmt(a, 3)},\ b={fmt(b, 3)}$",
    ]

    def state(t: int) -> str:
        return (
            rf"$\text{{epoch}}\ {steps[t]}:\quad {fmt(100 * kept[t], 1)}\%\ \text{{of each point's {n_neighbors} "
            rf"input neighbours are among its {n_neighbors} nearest in the plane}}$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=[*_coloured_points(shown[t], labels, classes, "UMAP_POINTS"), *right(t)],
                 traces=animated, layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(len(steps))
    ]
    finish_layout(
        fig,
        title=title,
        subtitle=(
            f"UMAP reimplemented (mini-batched SGD; no umap-learn needed) · {n_neighbors} neighbours, "
            f"min_dist {min_dist:g} · spectral start · each frame rescaled to unit spread"
        ),
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(steps))],
        slider_labels=[str(s) for s in steps],
        slider_prefix="Epoch: ",
        frame_duration=frame_duration,
        feature_names=["UMAP 1", "UMAP 2"],
        left_ranges=([-reach, reach], [-reach, reach]),
        right_axes={"x": dict(title="epoch", range=[0, steps[-1]]),
                    "y": dict(title="neighbours preserved", range=[0, 1.02])},
        theme=theme,
    )
    record(fig, UMAP_META_KEY, {
        "reimplementation": "UMAP (McInnes, Healy and Melville, 2018), epochs processed in small batches",
        "n_neighbors": n_neighbors, "min_dist": min_dist, "a": a, "b": b, "epochs": steps, "cross_entropy": loss,
        "neighbour_preservation": kept, "graph_edges": run["edges"],
        "display": "each frame rescaled to unit spread",
    })
    return fig


__all__ = ["UMAP_META_KEY", "build_umap_figure", "curve_parameters", "fuzzy_graph", "run_umap"]
