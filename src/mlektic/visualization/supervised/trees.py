r"""Decision trees grown level by level, and boosting stage by stage.

A tree splits a region in two where the weighted impurity falls the most,

.. math::

    \Delta=G(\text{node})-\tfrac{n_L}{n}G(L)-\tfrac{n_R}{n}G(R),\qquad
    G=1-\sum_k p_k^2\ \text{(Gini)}.

The tree lesson shows the fitted tree truncated at depth 0, 1, 2, …: its
regions (classification, two inputs) or its step function (regression, one
input), with the weighted impurity of its leaves.  The boosting lesson replays
``staged_predict``: scikit-learn's own record of the ensemble after every
stage, :math:`F_m(x)=F_{m-1}(x)+\nu\,h_m(x)`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from .._lesson_pipeline import final_estimator, model_matrix, preprocessing
from ..lesson_common import annotation_rows, closed, color, finish_layout, fmt, frame_updates, padded_box, record, rgba
from ..theme import data_marker_style, model_line_style

TREE_META_KEY = "mlektic_tree"
BOOSTING_META_KEY = "mlektic_boosting"
GRID = 120


def _structure(tree: Any) -> tuple[np.ndarray, np.ndarray]:
    """Each node's depth and parent (−1 for the root)."""
    count = tree.node_count
    depth = np.zeros(count, dtype=int)
    parent = np.full(count, -1)
    for node in range(count):
        for child in (tree.children_left[node], tree.children_right[node]):
            if child != -1:
                depth[child] = depth[node] + 1
                parent[child] = node
    return depth, parent


def truncated_leaves(tree: Any, depth: np.ndarray, level: int) -> list[int]:
    """The leaves of the tree cut at ``level``: nodes at that depth and shallower true leaves."""
    return [n for n in range(tree.node_count) if depth[n] == level or (depth[n] < level and tree.children_left[n] == -1)]


def _bounds(tree: Any, parent: np.ndarray, node: int, box: tuple) -> list[list[float]]:
    bounds = [list(box[0]), list(box[1])]
    child = node
    while parent[child] != -1:
        up = parent[child]
        feature, threshold = tree.feature[up], tree.threshold[up]
        if tree.children_left[up] == child:
            bounds[feature][1] = min(bounds[feature][1], threshold)
        else:
            bounds[feature][0] = max(bounds[feature][0], threshold)
        child = up
    return bounds


def _criterion_tex(criterion: str) -> str:
    if criterion == "gini":
        return r"G=1-\sum_k p_k^2"
    if criterion in {"entropy", "log_loss"}:
        return r"G=-\sum_k p_k\log_2 p_k"
    return r"G=\frac{1}{n}\sum_i\left(y_i-\bar y\right)^2"


def build_tree_figure(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: list[str],
    title: str,
    dec: int = 3,
    frame_duration: int = 900,
    theme: str | None = None,
) -> go.Figure:
    """Regions or step function of the tree cut at every depth, with leaf impurity per depth."""
    fitted = final_estimator(estimator)
    tree = fitted.tree_
    pipeline = preprocessing(estimator) is not None
    split_names = [f"u_{i + 1}" for i in range(fitted.n_features_in_)] if pipeline else feature_names
    depth, parent = _structure(tree)
    levels = list(range(int(depth.max()) + 1))
    classifier = hasattr(estimator, "classes_")
    weights = tree.weighted_n_node_samples
    total = float(weights[0])
    impurity = [float(sum(weights[n] * tree.impurity[n] for n in truncated_leaves(tree, depth, t)) / total) for t in levels]

    def node_value(node: int) -> np.ndarray:
        value = tree.value[node][0]
        return value / value.sum() if classifier else value

    def split_gain(node: int) -> float:
        left, right = tree.children_left[node], tree.children_right[node]
        return float(
            tree.impurity[node]
            - weights[left] / weights[node] * tree.impurity[left]
            - weights[right] / weights[node] * tree.impurity[right]
        )

    def best_new_split(t: int) -> str:
        nodes = [n for n in range(tree.node_count) if depth[n] == t - 1 and tree.children_left[n] != -1]
        if not nodes:
            return r"\text{no new split}"
        node = max(nodes, key=split_gain)
        return (
            rf"\text{{best new split: }}{split_names[tree.feature[node]]}\le{fmt(tree.threshold[node], dec)},"
            rf"\ \Delta={fmt(split_gain(node), dec)}"
        )

    def nodes_at_depth(points, t):
        nodes = fitted.apply(model_matrix(estimator, points))
        while np.any(depth[nodes] > t):
            deeper = depth[nodes] > t
            nodes[deeper] = parent[nodes[deeper]]
        return nodes

    fig = go.Figure()
    if classifier:
        classes = list(estimator.classes_)
        box = padded_box(X, pad=0.05)

        def classified(points, t):
            if t == levels[-1]:
                return np.searchsorted(classes, estimator.predict(points))
            return tree.value[nodes_at_depth(points, t), 0].argmax(axis=1)

        accuracy = [float(np.mean(np.asarray(classes)[classified(X, t)] == y)) for t in levels]

        def regions(t: int) -> list[go.Scatter]:
            traces = []
            leaves = truncated_leaves(tree, depth, t)
            for k in range(len(classes)):
                xs: list = []
                ys: list = []
                for node in leaves:
                    if int(np.argmax(node_value(node))) != k:
                        continue
                    (x0, x1), (y0, y1) = _bounds(tree, parent, node, box)
                    ring_x, ring_y = closed(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
                    xs += ring_x + [None]
                    ys += ring_y + [None]
                traces.append(go.Scatter(x=xs or [None], y=ys or [None], mode="lines", fill="toself",
                                         fillcolor=rgba(color(k), 0.18), line=dict(color=rgba(color(k), 0.8), width=1.5),
                                         name=f"Region → {classes[k]}", hoverinfo="skip", uid=f"TREE_REGION_{k}"))
            return traces

        if pipeline:
            # A transformed split need not be axis-aligned in the input plane.
            gx = np.linspace(*box[0], GRID, dtype=np.float32)
            gy = np.linspace(*box[1], GRID, dtype=np.float32)
            grid = np.column_stack([np.tile(gx, GRID), np.repeat(gy, GRID)])
            scale = [[i / max(1, len(classes) - 1), rgba(color(i), 0.25)] for i in range(len(classes))]
            if len(classes) == 1:
                scale.append([1, scale[0][1]])

            def grid_regions(t):
                z = classified(grid, t).reshape(GRID, GRID).astype(np.min_scalar_type(len(classes)))
                return [go.Heatmap(x=gx, y=gy, z=z, zmin=0, zmax=max(1, len(classes) - 1),
                                   colorscale=scale, showscale=False, hoverinfo="skip", uid="TREE_REGIONS")]

            regions = grid_regions

        for trace in regions(0):
            fig.add_trace(trace)
        for k, label in enumerate(classes):
            members = X[y == label]
            fig.add_trace(go.Scatter(x=members[:, 0], y=members[:, 1], mode="markers", name=f"class {label}",
                                     marker=dict(size=7, color=color(k), line=dict(color="rgba(0,0,0,0.4)", width=0.6)),
                                     hovertemplate=f"class {label}<br>(%{{x:.3f}}, %{{y:.3f}})<extra></extra>",
                                     uid=f"TREE_POINTS_{k}"))
        animated_left = [0] if pipeline else list(range(len(classes)))
        frame_left = regions
        left_ranges = box
        left_names = feature_names[:2]
        score, score_name = accuracy, "training accuracy"
    else:
        x = X[:, 0]
        grid = np.linspace(x.min(), x.max(), 400)

        def predict(t: int, points: np.ndarray) -> np.ndarray:
            raw = points.reshape(-1, 1)
            if t == levels[-1]:
                return estimator.predict(raw)
            return tree.value[nodes_at_depth(raw, t), 0, 0]

        mse = [float(np.mean((predict(t, x) - y) ** 2)) for t in levels]
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Data", marker=data_marker_style(theme=theme)))

        def frame_left(t: int) -> list[go.Scatter]:
            return [go.Scatter(x=grid, y=predict(t, grid), mode="lines", name="Model", line=model_line_style(theme=theme),
                               line_shape="hv", uid="MODEL_LINE")]

        for trace in frame_left(0):
            fig.add_trace(trace)
        animated_left = [1]
        span = float(np.ptp(y)) or 1.0
        left_ranges = ([float(x.min()), float(x.max())], [float(y.min()) - 0.1 * span, float(y.max()) + 0.1 * span])
        left_names = [feature_names[0], "y"]
        score, score_name = mse, "training MSE"

    fig.add_trace(go.Scatter(x=levels, y=impurity, mode="lines", line=dict(color="rgba(160,160,160,0.55)", dash="dot"),
                             showlegend=False, xaxis="x2", yaxis="y2", hoverinfo="skip", uid="TREE_IMPURITY_FULL"))

    def right(t: int) -> list[go.Scatter]:
        return [
            go.Scatter(x=levels[: t + 1], y=impurity[: t + 1], mode="lines+markers", name="Leaf impurity",
                       line=dict(color="#ab63fa", width=2.5), xaxis="x2", yaxis="y2",
                       hovertemplate="depth %{x}<br>impurity=%{y:.4f}<extra></extra>", uid="TREE_IMPURITY"),
            go.Scatter(x=levels[: t + 1], y=score[: t + 1], mode="lines+markers", name=score_name.capitalize(),
                       line=dict(color="#00cc96", width=2.5), xaxis="x2", yaxis="y2",
                       hovertemplate=f"depth %{{x}}<br>{score_name}=%{{y:.4f}}<extra></extra>", uid="TREE_SCORE"),
        ]

    first_right = len(fig.data)
    for trace in right(0):
        fig.add_trace(trace)
    animated = animated_left + [first_right, first_right + 1]
    criterion = str(fitted.criterion)
    equations = [
        rf"$\text{{split where }}\Delta=G(\text{{node}})-\frac{{n_L}}{{n}}G(L)-\frac{{n_R}}{{n}}G(R)"
        rf"\text{{ is largest}},\qquad {_criterion_tex(criterion)}$",
        r"$\text{leaf impurity}=\sum_{\text{leaves}}\frac{n_\ell}{n}G(\ell)$",
    ]

    def state(t: int) -> str:
        leaves = len(truncated_leaves(tree, depth, t))
        return (
            rf"$\text{{depth}}\ {t}:\ {leaves}\ \text{{leaves}},\quad \text{{impurity}}={fmt(impurity[t], dec)},\quad "
            rf"\text{{{score_name}}}={fmt(score[t], dec)},\quad {best_new_split(t)}$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=frame_updates([*frame_left(t), *right(t)]), traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in levels
    ]
    top = max(max(impurity), max(score))
    finish_layout(
        fig,
        title=title,
        subtitle=f"The fitted tree cut at every depth · {tree.node_count} nodes, depth {levels[-1]} · criterion {criterion}",
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in levels],
        slider_labels=[str(t) for t in levels],
        slider_prefix="Depth: ",
        frame_duration=frame_duration,
        feature_names=left_names,
        left_ranges=left_ranges,
        right_axes={"x": dict(title="depth", dtick=1), "y": dict(title="value", range=[0, 1.08 * top])},
        equal_scale=False,
        theme=theme,
    )
    record(fig, TREE_META_KEY, {
        "depths": levels, "leaf_impurity": impurity, score_name.replace(" ", "_"): score,
        "criterion": criterion, "node_count": int(tree.node_count),
    })
    return fig


def build_boosting_figure(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: list[str],
    max_frames: int = 40,
    title: str,
    dec: int = 3,
    frame_duration: int = 250,
    theme: str | None = None,
) -> go.Figure:
    """The ensemble after selected stages (left) and its training error per stage (right)."""
    classifier = hasattr(estimator, "classes_")
    fitted = final_estimator(estimator)
    kind = type(fitted).__name__
    forest = kind.startswith("RandomForest")

    def staged_predict(points):
        # Pipeline has no staged_predict. Apply its fitted prefix once for
        # intermediate stages and use its public prediction for the final fit.
        features = model_matrix(estimator, points)
        if forest:
            total = 0
            for n, tree in enumerate(fitted.estimators_[:-1], 1):
                if classifier:
                    total = total + tree.predict_proba(features)
                    yield fitted.classes_[total.argmax(axis=1)]
                else:
                    total = total + tree.predict(features)
                    yield total / n
        else:
            # Keep one stage pending so ensembles with early stopping also
            # finish on the exact fitted pipeline prediction.
            stages = iter(fitted.staged_predict(features))
            previous = next(stages)
            for prediction in stages:
                yield previous
                previous = prediction
        yield estimator.predict(points)

    staged_train = [np.asarray(p) for p in staged_predict(X)]
    if classifier:
        error = [float(np.mean(p != y)) for p in staged_train]
        error_name = "training error rate"
    else:
        error = [float(np.mean((p - y) ** 2)) for p in staged_train]
        error_name = "training MSE"
    stages = len(error)
    shown = np.unique(np.round(np.geomspace(1, stages, min(max_frames, stages))).astype(int)) - 1
    fig = go.Figure()
    if classifier:
        classes = list(estimator.classes_)
        box = padded_box(X, pad=0.05)
        gx = np.linspace(*box[0], GRID, dtype=np.float32)
        gy = np.linspace(*box[1], GRID, dtype=np.float32)
        grid = np.column_stack([np.repeat(gx[None, :], GRID, 0).ravel(), np.repeat(gy[:, None], GRID, 1).ravel()])
        staged_grid = list(staged_predict(grid))
        index = {label: k for k, label in enumerate(classes)}
        scale = [[k / max(len(classes) - 1, 1), rgba(color(k), 0.35)] for k in range(len(classes))]
        if len(classes) == 1:
            scale = [[0, rgba(color(0), 0.35)], [1, rgba(color(0), 0.35)]]

        def frame_left(m: int) -> list:
            z = np.vectorize(index.get)(np.asarray(staged_grid[m])).reshape(GRID, GRID).astype(np.min_scalar_type(len(classes)))
            return [go.Heatmap(x=gx, y=gy, z=z, zmin=0, zmax=max(len(classes) - 1, 1), colorscale=scale, showscale=False,
                               hoverinfo="skip", name="Predicted class", uid="BOOST_REGIONS")]

        for trace in frame_left(0):
            fig.add_trace(trace)
        for k, label in enumerate(classes):
            members = X[y == label]
            fig.add_trace(go.Scatter(x=members[:, 0], y=members[:, 1], mode="markers", name=f"class {label}",
                                     marker=dict(size=7, color=color(k), line=dict(color="rgba(0,0,0,0.4)", width=0.6)),
                                     hovertemplate=f"class {label}<extra></extra>", uid=f"BOOST_POINTS_{k}"))
        animated_left = [0]
        left_ranges, left_names = box, feature_names[:2]
    else:
        x = X[:, 0]
        grid = np.linspace(x.min(), x.max(), 400).reshape(-1, 1)
        staged_grid = list(staged_predict(grid))
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Data", marker=data_marker_style(theme=theme)))

        def frame_left(m: int) -> list:
            residual_x = np.column_stack([x, x, np.full(len(x), np.nan)]).ravel()
            residual_y = np.column_stack([y, staged_train[m], np.full(len(x), np.nan)]).ravel()
            return [
                go.Scatter(x=grid[:, 0], y=staged_grid[m], mode="lines", name="Model", line=model_line_style(theme=theme),
                           uid="MODEL_LINE"),
                go.Scatter(x=[None if np.isnan(v) else float(v) for v in residual_x],
                           y=[None if np.isnan(v) else float(v) for v in residual_y], mode="lines",
                           line=dict(color="rgba(239,85,59,0.5)", width=1), name="Residuals yᵢ − F_m(xᵢ)",
                           hoverinfo="skip", uid="BOOST_RESIDUALS"),
            ]

        for trace in frame_left(0):
            fig.add_trace(trace)
        animated_left = [1, 2]
        span = float(np.ptp(y)) or 1.0
        left_ranges = ([float(x.min()), float(x.max())], [float(y.min()) - 0.1 * span, float(y.max()) + 0.1 * span])
        left_names = [feature_names[0], "y"]

    stage_axis = list(range(1, stages + 1))
    fig.add_trace(go.Scatter(x=stage_axis, y=error, mode="lines", line=dict(color="rgba(160,160,160,0.55)", dash="dot"),
                             showlegend=False, xaxis="x2", yaxis="y2", hoverinfo="skip", uid="BOOST_ERROR_FULL"))

    def right(m: int) -> list[go.Scatter]:
        return [go.Scatter(x=stage_axis[: m + 1], y=error[: m + 1], mode="lines", name=error_name.capitalize(),
                           line=dict(color="#ab63fa", width=2.5), xaxis="x2", yaxis="y2",
                           hovertemplate=f"stage %{{x}}<br>{error_name}=%{{y:.4f}}<extra></extra>", uid="BOOST_ERROR"),
                go.Scatter(x=[m + 1], y=[error[m]], mode="markers", showlegend=False,
                           marker=dict(size=11, color="#ab63fa", line=dict(color="#ffffff", width=2)),
                           xaxis="x2", yaxis="y2", hoverinfo="skip", uid="BOOST_CURRENT")]

    first_right = len(fig.data)
    for trace in right(0):
        fig.add_trace(trace)
    animated = animated_left + [first_right, first_right + 1]
    if forest:
        rule = r"$F_m(x)=\frac{1}{m}\sum_{j=1}^m h_j(x)$"
        detail = (r"$\hat y=\arg\max_k F_{m,k}(x),\quad h_j(x)=\text{class probabilities from tree }j$"
                  if classifier else r"$h_j(x)=\text{prediction from tree }j$")
    elif kind.startswith("AdaBoost"):
        rule = r"$F_M(x)=\sum_{m=1}^{M}\alpha_m h_m(x),\qquad \alpha_m\ \text{grows as stage } m\text{'s weighted error falls}$"
        detail = r"$\text{each stage reweights the rows its predecessors got wrong}$"
    else:
        rate = fmt(float(getattr(fitted, "learning_rate", 1.0)), 3)
        rule = rf"$F_m(x)=F_{{m-1}}(x)+\nu\,h_m(x),\qquad \nu={rate}$"
        detail = r"$h_m\ \text{fits the negative gradient of the loss: }\ r_{im}=-\frac{\partial L(y_i,F)}{\partial F}\Big|_{F_{m-1}(x_i)}$"

    def state(m: int) -> str:
        return rf"$m={m + 1}:\quad \text{{{error_name}}}={fmt(error[m], dec)}$"

    fig.frames = [
        go.Frame(name=str(int(m)), data=frame_updates([*frame_left(int(m)), *right(int(m))]), traces=animated,
                 layout=go.Layout(annotations=annotation_rows([rule, detail, state(int(m))], theme=theme)))
        for m in shown
    ]
    finish_layout(
        fig,
        title=title,
        subtitle=f"{kind}: predictions after each stage · {stages} stages",
        annotations=[rule, detail, state(int(shown[0]))],
        frame_names=[str(int(m)) for m in shown],
        slider_labels=[str(int(m) + 1) for m in shown],
        slider_prefix="Stage: ",
        frame_duration=frame_duration,
        feature_names=left_names,
        left_ranges=left_ranges,
        right_axes={"x": dict(title="stage m", type="log"), "y": dict(title=error_name, range=[0, 1.08 * max(max(error), 1e-12)])},
        equal_scale=False,
        theme=theme,
    )
    record(fig, BOOSTING_META_KEY, {
        "estimator": kind, "stages": stages, "displayed_stages": [int(m) + 1 for m in shown],
        error_name.replace(" ", "_"): error, "recorded": "tree_average" if forest else "staged_predict",
    })
    return fig


__all__ = ["BOOSTING_META_KEY", "TREE_META_KEY", "build_boosting_figure", "build_tree_figure", "truncated_leaves"]
