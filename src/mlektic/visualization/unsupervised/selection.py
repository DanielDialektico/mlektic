r"""Choosing how many: K-Means clusters (elbow and silhouette) and principal components (scree and reconstruction).

Optimal inertia cannot increase as :math:`k` grows, so the lesson pairs it with the
silhouette :math:`s_i=\frac{b_i-a_i}{\max(a_i,b_i)}` (:math:`a_i` the mean
distance to the own cluster, :math:`b_i` to the nearest other one): the elbow
is where inertia stops falling fast, and the best :math:`k` by silhouette is
the one whose clusters are most compact and most separated.  Every frame is a
clone of the estimator fitted with that :math:`k`.

Keeping :math:`k` principal components reconstructs
:math:`\hat x=\bar x+W_k^\top W_k(x-\bar x)`; its mean squared error is the
variance of the components left out.  The scree plot shows how much variance
each component carries.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import annotation_rows, closed, color, finish_layout, fmt, padded_box, record, rgba, voronoi_cells

ELBOW_META_KEY = "mlektic_kmeans_selection"
SCREE_META_KEY = "mlektic_pca_reconstruction"


def elbow_point(ks: list[int], inertia: list[float]) -> int:
    """The k farthest below the chord from the first to the last inertia (the "knee")."""
    if len(ks) < 3:
        return ks[0]
    x = (np.asarray(ks, dtype=float) - ks[0]) / (ks[-1] - ks[0])
    span = inertia[0] - inertia[-1]
    y = (np.asarray(inertia) - inertia[-1]) / span if span > 0 else np.zeros(len(ks))
    return int(ks[int(np.argmax((1 - x) - y))])


def build_kmeans_selection_figure(
    estimator: Any,
    X: np.ndarray,
    *,
    ks: list[int],
    feature_names: list[str],
    title: str,
    dec: int = 3,
    frame_duration: int = 700,
    theme: str | None = None,
) -> go.Figure:
    """Clusters and Voronoi cells for every k (left); inertia and mean silhouette against k (right)."""
    from sklearn.base import clone
    from sklearn.metrics import silhouette_samples

    box = padded_box(X)
    states = []
    for k in ks:
        model = clone(estimator).set_params(n_clusters=int(k)).fit(X)
        silhouette = silhouette_samples(X, model.labels_) if 1 < k < len(X) else np.full(len(X), np.nan)
        states.append({"k": k, "labels": model.labels_, "centres": model.cluster_centers_,
                       "inertia": float(model.inertia_), "silhouette": silhouette,
                       "mean_silhouette": float(np.mean(silhouette)) if k > 1 else float("nan")})
    biggest = max(ks)
    inertia = [s["inertia"] for s in states]
    means = [s["mean_silhouette"] for s in states]
    elbow = elbow_point(ks, inertia)
    best = ks[int(np.nanargmax(means))] if np.any(np.isfinite(means)) else ks[0]
    fig = go.Figure()

    def left(t: int) -> list[go.Scatter]:
        s = states[t]
        cells = voronoi_cells(s["centres"], box)
        traces = []
        for j in range(biggest):
            xs, ys = closed(cells[j]) if j < s["k"] else ([None], [None])
            traces.append(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=rgba(color(j), 0.12),
                                     line=dict(color=rgba(color(j), 0.5), width=1), showlegend=False,
                                     hoverinfo="skip", uid=f"ELBOW_CELL_{j}"))
        negative = s["silhouette"] < 0
        for j in range(biggest):
            members = (s["labels"] == j) & ~negative if j < s["k"] else np.zeros(len(X), dtype=bool)
            traces.append(go.Scatter(x=X[members, 0] if members.any() else [None],
                                     y=X[members, 1] if members.any() else [None], mode="markers",
                                     marker=dict(size=7, color=color(j), line=dict(color="rgba(0,0,0,0.4)", width=0.6)),
                                     name="Points by cluster", showlegend=j == 0, legendgroup="points",
                                     hovertemplate="(%{x:.3f}, %{y:.3f})<extra></extra>", uid=f"ELBOW_POINTS_{j}"))
        traces.append(go.Scatter(x=X[negative, 0] if negative.any() else [None],
                                 y=X[negative, 1] if negative.any() else [None], mode="markers",
                                 marker=dict(symbol="x-thin-open", size=10, color="#ef553b", line=dict(width=2)),
                                 name="Silhouette < 0", hoverinfo="skip", uid="ELBOW_NEGATIVE"))
        traces.append(go.Scatter(x=s["centres"][:, 0], y=s["centres"][:, 1], mode="markers", name="Centres",
                                 marker=dict(symbol="x", size=13, color="#ffffff", line=dict(color="#111", width=1.5)),
                                 hoverinfo="skip", uid="ELBOW_CENTRES"))
        return traces

    for trace in left(0):
        fig.add_trace(trace)
    left_count = len(fig.data)
    top = max(inertia) * 1.05
    fig.add_trace(go.Scatter(x=[elbow, elbow], y=[0, top], mode="lines", line=dict(color="rgba(255,209,102,0.7)",
                             dash="dash"), name=f"Elbow k = {elbow}", xaxis="x2", yaxis="y2", hoverinfo="skip",
                             uid="ELBOW_KNEE"))
    estimator_k = int(estimator.n_clusters)

    def right(t: int) -> list[go.Scatter]:
        return [
            go.Scatter(x=ks[: t + 1], y=inertia[: t + 1], mode="lines+markers", name="Inertia",
                       line=dict(color="#8fb8de", width=2.5), xaxis="x2", yaxis="y2",
                       hovertemplate="k=%{x}<br>inertia=%{y:.4g}<extra></extra>", uid="ELBOW_INERTIA"),
            go.Scatter(x=ks[: t + 1], y=means[: t + 1], mode="lines+markers", name="Mean silhouette (right axis)",
                       line=dict(color="#00cc96", width=2.5), xaxis="x2", yaxis="y3",
                       hovertemplate="k=%{x}<br>silhouette=%{y:.3f}<extra></extra>", uid="ELBOW_SILHOUETTE"),
        ]

    first_right = len(fig.data)
    for trace in right(0):
        fig.add_trace(trace)
    if estimator_k in ks:
        fig.add_trace(go.Scatter(x=[estimator_k], y=[means[ks.index(estimator_k)]], mode="markers", xaxis="x2",
                                 yaxis="y3", name=f"Estimator k = {estimator_k}", hoverinfo="skip",
                                 marker=dict(symbol="star", size=15, color="#ffd166", line=dict(color="#111", width=1)),
                                 uid="ELBOW_ESTIMATOR"))
    animated = [*range(left_count), first_right, first_right + 1]
    equations = [
        r"$\text{inertia}(k)=\sum_i\lVert x_i-\mu_{c(i)}\rVert^2\ \ (\text{nonincreasing at the global optimum as }k\text{ grows}),\qquad "
        r"s_i=\frac{b_i-a_i}{\max(a_i,b_i)}\in[-1,1]$",
        r"$a_i=\text{mean distance to its own cluster},\quad b_i=\text{to the nearest other cluster}$",
    ]

    def state(t: int) -> str:
        s = states[t]
        sil = r"\text{undefined for one cluster}" if s["k"] == 1 else fmt(s["mean_silhouette"], dec)
        negatives = int(np.sum(s["silhouette"] < 0))
        return (
            rf"$k={s['k']}:\quad \text{{inertia}}={s['inertia']:.4g},\quad \bar s={sil},\quad "
            rf"{negatives}\ \text{{points with }}s_i<0$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=[*left(t), *right(t)], traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(len(ks))
    ]
    finish_layout(
        fig,
        title=title,
        subtitle=f"Elbow at k = {elbow} · best mean silhouette at k = {best} · every frame a clone fitted with that k",
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(ks))],
        slider_labels=[str(k) for k in ks],
        slider_prefix="k = ",
        frame_duration=frame_duration,
        feature_names=feature_names,
        left_ranges=box,
        right_axes={"x": dict(title="k (clusters)", range=[min(ks) - 0.5, max(ks) + 0.5], dtick=1),
                    "y": dict(title="inertia", range=[0, top])},
        theme=theme,
    )
    fig.update_layout(yaxis3=dict(overlaying="y2", side="right", anchor="x2", range=[-0.1, 1.0],
                                  title="mean silhouette", showgrid=False, zeroline=False))
    record(fig, ELBOW_META_KEY, {
        "ks": list(ks), "inertia": inertia, "mean_silhouette": means, "elbow_k": elbow, "best_silhouette_k": best,
        "estimator_k": estimator_k,
    })
    return fig


def reconstruct(estimator: Any, X: np.ndarray, k: int) -> np.ndarray:
    """``X`` rebuilt from its first ``k`` principal components."""
    components = np.asarray(estimator.components_)[:k]
    centred = X - estimator.mean_
    return estimator.mean_ + centred @ components.T @ components


def _tile(rows: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Images side by side with one blank column between them."""
    height, width = shape
    out = np.full((height, len(rows) * (width + 1) - 1), np.nan)
    for i, row in enumerate(rows):
        out[:, i * (width + 1): i * (width + 1) + width] = row.reshape(shape)
    return out


def build_pca_reconstruction_figure(
    estimator: Any,
    X: np.ndarray,
    *,
    ks: list[int],
    rows: list[int],
    image_shape: tuple[int, int] | None,
    inverse=None,
    scores=None,
    title: str,
    dec: int = 3,
    frame_duration: int = 500,
    theme: str | None = None,
) -> go.Figure:
    """Chosen rows and their k-component reconstruction (left); the scree plot with k marked (right)."""
    ratios = np.asarray(estimator.explained_variance_ratio_, dtype=float)
    cumulative = np.cumsum(ratios)
    total = float(np.sum(np.var(X, axis=0, ddof=1)))
    errors = []
    reconstructions = []
    for k in ks:
        if scores is None:
            rebuilt = reconstruct(estimator, X, k)
        else:
            retained_scores = np.array(scores, copy=True)
            retained_scores[:, k:] = 0
            rebuilt = estimator.inverse_transform(retained_scores)
        reconstructions.append(rebuilt[rows] if inverse is None else inverse(rebuilt[rows]))
        errors.append(float(np.mean(np.sum((X - rebuilt) ** 2, axis=1))))
    originals = X[rows] if inverse is None else inverse(X[rows])
    components = np.arange(1, len(ratios) + 1)
    fig = go.Figure()
    if image_shape is not None:
        top = _tile(originals, image_shape)
        lo, hi = float(np.nanmin(originals)), float(np.nanmax(originals))

        def left(t: int) -> list:
            z = np.vstack([top, np.full((1, top.shape[1]), np.nan), _tile(reconstructions[t], image_shape)])
            return [go.Heatmap(z=z, zmin=lo, zmax=hi, colorscale="Greys", reversescale=True, showscale=False,
                               name="Originals / rebuilt", showlegend=True,
                               hovertemplate="value=%{z:.3f}<extra></extra>", uid="SCREE_IMAGES")]

        left_axes = {"x": dict(visible=False, range=None, autorange=True),
                     "y": dict(visible=False, range=None, autorange="reversed")}
    else:
        features = np.arange(1, X.shape[1] + 1)

        def left(t: int) -> list:
            traces = []
            for i in range(len(rows)):
                traces.append(go.Scatter(x=features, y=originals[i], mode="lines+markers", showlegend=i == 0,
                                         name="Original rows", legendgroup="original",
                                         line=dict(color=color(i), dash="dot", width=1.5), marker=dict(size=5),
                                         hovertemplate="feature %{x}<br>%{y:.3f}<extra></extra>",
                                         uid=f"SCREE_ORIGINAL_{i}"))
                traces.append(go.Scatter(x=features, y=reconstructions[t][i], mode="lines", showlegend=i == 0,
                                         name="Reconstructions", legendgroup="rebuilt",
                                         line=dict(color=color(i), width=2.5),
                                         hovertemplate="feature %{x}<br>%{y:.3f}<extra></extra>",
                                         uid=f"SCREE_REBUILT_{i}"))
            return traces

        values = np.concatenate([originals.ravel(), np.concatenate([r.ravel() for r in reconstructions])])
        pad = 0.06 * float(np.ptp(values) or 1.0)
        left_axes = {"x": dict(title="feature", range=[0.5, X.shape[1] + 0.5]),
                     "y": dict(title="value", range=[float(values.min()) - pad, float(values.max()) + pad])}

    for trace in left(0):
        fig.add_trace(trace)
    left_count = len(fig.data)
    fig.add_trace(go.Scatter(x=components, y=cumulative, mode="lines+markers", name="Cumulative share",
                             line=dict(color="#00cc96", width=2), marker=dict(size=5), xaxis="x2", yaxis="y2",
                             hovertemplate="%{x} components<br>%{y:.3f} of the variance<extra></extra>",
                             uid="SCREE_CUMULATIVE"))

    def right(t: int) -> list[go.Bar]:
        kept = components <= ks[t]
        return [go.Bar(x=components, y=ratios, name="Share per PC (kept)",
                       marker=dict(color=["#ffd166" if keep else "rgba(143,184,222,0.5)" for keep in kept]),
                       xaxis="x2", yaxis="y2", hovertemplate="PC%{x}<br>%{y:.3f} of the variance<extra></extra>",
                       uid="SCREE_BARS")]

    first_right = len(fig.data)
    for trace in right(0):
        fig.add_trace(trace)
    animated = [*range(left_count), first_right]
    equations = [
        r"$\hat x=\bar x+W_k^\top W_k\,(x-\bar x),\qquad W_k=\text{the first }k\text{ principal axes}$",
        r"$\frac1n\sum_i\lVert x_i-\hat x_i\rVert^2="
        r"\frac1n\sum_i\left(\lVert x_i-\bar x\rVert^2-\lVert W_k(x_i-\bar x)\rVert^2\right)$",
    ]

    def state(t: int) -> str:
        k = ks[t]
        return (
            rf"$k={k}:\quad \text{{variance kept}}={fmt(cumulative[k - 1], dec)},\quad "
            rf"\text{{mean squared reconstruction error}}={errors[t]:.4g}$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=[*left(t), *right(t)], traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(len(ks))
    ]
    finish_layout(
        fig,
        title=title,
        subtitle=f"{len(rows)} rows rebuilt from k of {len(ratios)} components"
                 + (f" · {int(np.searchsorted(cumulative, 0.9)) + 1} components keep 90% of the variance"
                    if cumulative[-1] >= 0.9 else ""),
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(ks))],
        slider_labels=[str(k) for k in ks],
        slider_prefix="k = ",
        frame_duration=frame_duration,
        feature_names=["", ""],
        left_ranges=([0, 1], [0, 1]),
        right_axes={"x": dict(title="component", range=[0.4, len(ratios) + 0.6]),
                    "y": dict(title="share of the variance", range=[0, 1.04])},
        equal_scale=image_shape is not None,
        theme=theme,
    )
    fig.update_layout(xaxis=left_axes["x"], yaxis=left_axes["y"])
    # Orthogonal projection retains only the energy along the stored axes.
    centred = X - estimator.mean_
    energy = float(np.sum(centred**2))
    retained = np.cumsum(np.sum((centred @ estimator.components_.T) ** 2, axis=0))
    left_out = [max(0.0, energy - float(retained[k - 1])) / len(X) for k in ks]
    record(fig, SCREE_META_KEY, {
        "ks": list(ks), "explained_variance_ratio": ratios.tolist(), "reconstruction_mse": errors,
        "variance_left_out": left_out, "rows": list(rows), "total_variance": total,
    })
    return fig


__all__ = [
    "ELBOW_META_KEY",
    "SCREE_META_KEY",
    "build_kmeans_selection_figure",
    "build_pca_reconstruction_figure",
    "elbow_point",
    "reconstruct",
]
