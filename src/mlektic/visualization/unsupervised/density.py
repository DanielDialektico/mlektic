r"""DBSCAN cluster expansion and agglomerative merging.

DBSCAN calls a point *core* when its :math:`\varepsilon`-ball holds at least
``min_samples`` points; a cluster grows from a core point through every point
reachable by chains of core points, and whatever no cluster reaches is noise.
The replay is scikit-learn's own expansion order (points in index order, a
stack of neighbours), so it ends on the estimator's ``labels_`` exactly.

Agglomerative clustering starts from every point alone and merges the two
closest clusters, again and again; the dendrogram records the merge heights.
The lesson cuts the dendrogram lower and lower, from many clusters down to the
estimator's ``n_clusters_``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import UNASSIGNED_COLOR, annotation_rows, color, finish_layout, padded_box, record

DBSCAN_META_KEY = "mlektic_dbscan"
HIERARCHY_META_KEY = "mlektic_hierarchy"


def dbscan_replay(estimator: Any, X: np.ndarray) -> tuple[list[np.ndarray], list[list[int]], np.ndarray]:
    """Labels after each expansion of a core point, the points expanded, and the core mask."""
    from sklearn.neighbors import NearestNeighbors

    eps, min_samples = float(estimator.eps), int(estimator.min_samples)
    # The estimator's own neighbour search, so points at distance ≈ ε fall on the same side.
    search = NearestNeighbors(radius=eps, algorithm=estimator.algorithm, leaf_size=estimator.leaf_size,
                              metric=estimator.metric, metric_params=estimator.metric_params, p=estimator.p)
    neighbours = search.fit(X).radius_neighbors(X, return_distance=False)
    core = np.array([len(n) >= min_samples for n in neighbours])
    labels = np.full(len(X), -1)
    states: list[np.ndarray] = [labels.copy()]
    expanded: list[list[int]] = [[]]
    cluster = 0
    # scikit-learn's dbscan_inner: label on pop, push every unlabelled neighbour of a core point.
    for start in range(len(X)):
        if labels[start] != -1 or not core[start]:
            continue
        stack: list[int] = []
        point = start
        while True:
            if labels[point] == -1:
                labels[point] = cluster
                if core[point]:
                    stack.extend(int(other) for other in neighbours[point] if labels[other] == -1)
                    states.append(labels.copy())
                    expanded.append([int(point)])
            if not stack:
                break
            point = stack.pop()
        cluster += 1
    # Border points popped after the last core expansion are labelled after its frame.
    if not np.array_equal(states[-1], labels):
        states.append(labels.copy())
        expanded.append([])
    return states, expanded, core


def build_dbscan_figure(
    estimator: Any,
    X: np.ndarray,
    *,
    feature_names: list[str],
    max_frames: int = 50,
    title: str,
    frame_duration: int = 250,
    theme: str | None = None,
) -> go.Figure:
    """Clusters growing through ε-balls of core points (left), labelled points per step (right)."""
    eps, min_samples = float(estimator.eps), int(estimator.min_samples)
    states, expanded, core = dbscan_replay(estimator, X)
    count = len(states)
    shown = np.unique(np.round(np.linspace(0, count - 1, min(max_frames, count))).astype(int))
    box = padded_box(X, pad=0.08)
    angle = np.linspace(0, 2 * np.pi, 48)
    clusters_found = [int(state.max()) + 1 for state in states]
    labelled = [int(np.sum(state >= 0)) for state in states]
    final = states[-1]
    clusters = int(final.max()) + 1

    def left(t: int) -> list[go.Scatter]:
        state = states[t]
        last = int(t == shown[-1])
        traces = []
        for k in range(clusters):
            members = np.flatnonzero(state == k)
            traces.append(go.Scatter(
                x=X[members, 0].tolist() or [None], y=X[members, 1].tolist() or [None], mode="markers",
                marker=dict(size=[9 if core[i] else 6 for i in members] or 6, color=color(k),
                            line=dict(color="rgba(0,0,0,0.45)", width=0.6)),
                name=f"Cluster {k + 1}", hovertemplate=f"cluster {k + 1}<extra></extra>", uid=f"DBSCAN_CLUSTER_{k}"))
        rest = np.flatnonzero(state < 0)
        traces.append(go.Scatter(
            x=X[rest, 0].tolist() or [None], y=X[rest, 1].tolist() or [None], mode="markers",
            marker=dict(size=7, color="#111111" if last else UNASSIGNED_COLOR, symbol="x" if last else "circle"),
            name="Noise" if last else "Not reached yet", hoverinfo="skip", uid="DBSCAN_REST"))
        # The ε-balls of the core points expanded since the previous frame.
        previous = shown[max(int(np.searchsorted(shown, t)) - 1, 0)]
        recent = [p for step in range(previous + 1, t + 1) for p in expanded[step]][-12:]
        xs: list = []
        ys: list = []
        for point in recent:
            xs += (X[point, 0] + eps * np.cos(angle)).tolist() + [None]
            ys += (X[point, 1] + eps * np.sin(angle)).tolist() + [None]
        traces.append(go.Scatter(x=xs or [None], y=ys or [None], mode="lines", line=dict(color="#ffd166", width=1.5),
                                 name="ε-balls expanded", hoverinfo="skip", uid="DBSCAN_BALLS"))
        return traces

    def right(t: int) -> list[go.Scatter]:
        steps = list(range(t + 1))
        return [go.Scatter(x=steps, y=labelled[: t + 1], mode="lines", name="Points in a cluster",
                           line=dict(color="#00cc96", width=2.5), xaxis="x2", yaxis="y2",
                           hovertemplate="step %{x}<br>%{y} points<extra></extra>", uid="DBSCAN_LABELLED")]

    fig = go.Figure()
    for trace in [*left(0), *right(0)]:
        fig.add_trace(trace)
    animated = list(range(len(fig.data)))
    equations = [
        rf"$N_\varepsilon(x)=\{{\,x_j:\lVert x_j-x\rVert\le\varepsilon\,\}},\quad \varepsilon={eps:g};\qquad "
        rf"x\ \text{{is core}}\iff |N_\varepsilon(x)|\ge{min_samples}$",
        r"$\text{a cluster grows through the }\varepsilon\text{-balls of its core points; "
        r"points no cluster reaches are noise}$",
    ]

    def state(t: int) -> str:
        return (
            rf"$\text{{step}}\ {t}:\quad {clusters_found[t]}\ \text{{clusters}},\quad "
            rf"{labelled[t]}/{len(X)}\ \text{{points reached}},\quad {int(core.sum())}\ \text{{core points}}$"
        )

    fig.frames = [
        go.Frame(name=str(int(t)), data=[*left(int(t)), *right(int(t))], traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(int(t))], theme=theme)))
        for t in shown
    ]
    matches = bool(np.array_equal(final, np.asarray(estimator.labels_)))
    finish_layout(
        fig,
        title=title,
        subtitle=(
            f"scikit-learn's expansion order · {clusters} clusters, {int(np.sum(final < 0))} noise points · "
            + ("ends on the estimator's labels" if matches else "differs from the estimator's labels")
        ),
        annotations=[*equations, state(0)],
        frame_names=[str(int(t)) for t in shown],
        slider_labels=[str(int(t)) for t in shown],
        slider_prefix="Expansion step: ",
        frame_duration=frame_duration,
        feature_names=feature_names,
        left_ranges=box,
        right_axes={"x": dict(title="expansion step", range=[0, count]), "y": dict(title="points in a cluster",
                                                                              range=[0, len(X) * 1.04])},
        theme=theme,
    )
    record(fig, DBSCAN_META_KEY, {
        "eps": eps, "min_samples": min_samples, "core_points": int(core.sum()), "clusters": clusters,
        "noise_points": int(np.sum(final < 0)), "expansion_steps": count - 1,
        "displayed_steps": [int(t) for t in shown], "matches_estimator": matches,
    })
    return fig


def build_hierarchy_figure(
    estimator: Any,
    X: np.ndarray,
    *,
    feature_names: list[str],
    max_frames: int = 30,
    title: str,
    frame_duration: int = 500,
    theme: str | None = None,
) -> go.Figure:
    """Clusters at a falling number of groups (left) and the dendrogram with the moving cut (right)."""
    from scipy.cluster.hierarchy import dendrogram, fcluster, linkage

    method = str(estimator.linkage)
    tree = linkage(X, method=method, metric="euclidean")
    n = len(X)
    final_k = int(estimator.n_clusters_)
    top_k = min(n, max(final_k + 1, 40))
    ks = np.unique(np.round(np.geomspace(top_k, final_k, max_frames)).astype(int))[::-1]
    heights = tree[:, 2]
    box = padded_box(X, pad=0.08)
    drawing = dendrogram(tree, no_plot=True, truncate_mode="lastp", p=min(n, 60))

    def cut_height(k: int) -> float:
        # Between the merge that leaves k clusters and the next one.
        upper = heights[n - k] if n - k < len(heights) else heights[-1] * 1.05
        lower = heights[n - k - 1] if n - k - 1 >= 0 else 0.0
        return float((upper + lower) / 2)

    def left(k: int) -> list[go.Scatter]:
        groups = fcluster(tree, t=k, criterion="maxclust") - 1
        # Colour the largest groups first so colours stay put as clusters merge.
        order = np.argsort(-np.bincount(groups))
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        return [go.Scatter(x=X[:, 0], y=X[:, 1], mode="markers",
                           marker=dict(size=7, color=[color(rank[g]) if rank[g] < 6 else UNASSIGNED_COLOR for g in groups],
                                       line=dict(color="rgba(0,0,0,0.4)", width=0.6)),
                           name="Points by cluster", hovertemplate="cluster %{customdata}<extra></extra>",
                           customdata=(rank[groups] + 1).tolist(), uid="HIER_POINTS")]

    def right(k: int) -> list[go.Scatter]:
        h = cut_height(k)
        return [go.Scatter(x=[0, 10 * len(drawing["leaves"])], y=[h, h], mode="lines", name="Cut",
                           line=dict(color="#ef553b", width=2.5, dash="dash"), xaxis="x2", yaxis="y2",
                           hovertemplate=f"height {h:.3f}<extra></extra>", uid="HIER_CUT")]

    fig = go.Figure()
    for trace in left(int(ks[0])):
        fig.add_trace(trace)
    xs: list = []
    ys: list = []
    for icoord, dcoord in zip(drawing["icoord"], drawing["dcoord"]):
        xs += list(icoord) + [None]
        ys += list(dcoord) + [None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(170,170,170,0.9)", width=1.2),
                             name="Dendrogram", xaxis="x2", yaxis="y2", hoverinfo="skip", uid="HIER_DENDROGRAM"))
    for trace in right(int(ks[0])):
        fig.add_trace(trace)
    animated = [0, 2]
    linkage_tex = {
        "ward": r"\Delta(A,B)=\frac{|A||B|}{|A|+|B|}\lVert\bar a-\bar b\rVert^2",
        "complete": r"d(A,B)=\max_{a\in A,b\in B}\lVert a-b\rVert",
        "average": r"d(A,B)=\frac{1}{|A||B|}\sum_{a,b}\lVert a-b\rVert",
        "single": r"d(A,B)=\min_{a\in A,b\in B}\lVert a-b\rVert",
    }[method]
    equations = [
        rf"$\text{{merge the two closest clusters, }}{linkage_tex}$",
        r"$\text{cutting the dendrogram at height } h \text{ leaves the clusters merged below } h$",
    ]

    def state(k: int) -> str:
        return rf"$k={k}\ \text{{clusters}}:\quad \text{{cut at }}h={cut_height(k):.3f}$"

    fig.frames = [
        go.Frame(name=str(int(k)), data=[*left(int(k)), *right(int(k))], traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(int(k))], theme=theme)))
        for k in ks
    ]
    expected = fcluster(tree, t=final_k, criterion="maxclust")
    from sklearn.metrics import adjusted_rand_score

    agreement = float(adjusted_rand_score(expected, estimator.labels_))
    finish_layout(
        fig,
        title=title,
        subtitle=f"{method} linkage · the cut falls to the estimator's {final_k} clusters · leaves beyond 60 are grouped",
        annotations=[*equations, state(int(ks[0]))],
        frame_names=[str(int(k)) for k in ks],
        slider_labels=[str(int(k)) for k in ks],
        slider_prefix="Clusters: ",
        frame_duration=frame_duration,
        feature_names=feature_names,
        left_ranges=box,
        right_axes={"x": dict(title="points (grouped leaves)", showticklabels=False),
                    "y": dict(title="merge height", range=[0, float(heights[-1]) * 1.05])},
        theme=theme,
    )
    record(fig, HIERARCHY_META_KEY, {
        "linkage": method, "cluster_counts": [int(k) for k in ks], "merge_heights": heights.tolist(),
        "estimator_clusters": final_k, "agreement_with_estimator": agreement,
    })
    return fig


__all__ = ["DBSCAN_META_KEY", "HIERARCHY_META_KEY", "build_dbscan_figure", "build_hierarchy_figure", "dbscan_replay"]
