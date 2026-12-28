r"""k-nearest neighbours as k grows, and support-vector margins as C grows.

KNN predicts the majority class of the :math:`k` nearest training points: at
:math:`k=1` every training point owns its Voronoi cell (zero training error,
jagged boundary); larger :math:`k` smooths the boundary.  The right panel
compares training accuracy with five-fold cross-validated accuracy.

A soft-margin SVM minimises :math:`\tfrac12\lVert w\rVert^2+C\sum_i\xi_i`:
small :math:`C` buys a wide margin with many violations, large :math:`C` a
narrow one.  The lesson raises :math:`C` to the estimator's own value and draws
the boundary :math:`f(x)=0`, the margins :math:`f(x)=\pm1`, and the support
vectors.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from .._lesson_pipeline import final_estimator
from ..lesson_common import annotation_rows, color, finish_layout, fmt, frame_updates, padded_box, record, rgba

KNN_META_KEY = "mlektic_knn"
SVM_META_KEY = "mlektic_svm"
GRID = 110


def _grid(box: tuple, size: int = GRID) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = np.linspace(*box[0], size, dtype=np.float32)
    gy = np.linspace(*box[1], size, dtype=np.float32)
    return gx, gy, np.column_stack([np.repeat(gx[None, :], size, 0).ravel(), np.repeat(gy[:, None], size, 1).ravel()])


def _points(fig: go.Figure, X: np.ndarray, y: np.ndarray, classes: list) -> None:
    for k, label in enumerate(classes):
        members = X[y == label]
        fig.add_trace(go.Scatter(x=members[:, 0], y=members[:, 1], mode="markers", name=f"class {label}",
                                 marker=dict(size=7, color=color(k), line=dict(color="rgba(0,0,0,0.4)", width=0.6)),
                                 hovertemplate=f"class {label}<br>(%{{x:.3f}}, %{{y:.3f}})<extra></extra>",
                                 uid=f"LESSON_POINTS_{k}"))


def _class_scale(count: int) -> list:
    if count == 1:
        return [[0, rgba(color(0), 0.3)], [1, rgba(color(0), 0.3)]]
    return [[k / (count - 1), rgba(color(k), 0.3)] for k in range(count)]


def build_knn_figure(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    ks: list[int],
    feature_names: list[str],
    title: str,
    dec: int = 3,
    frame_duration: int = 500,
    theme: str | None = None,
) -> go.Figure:
    """Decision regions for every k (left), training and cross-validated accuracy (right)."""
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score

    classes = list(estimator.classes_)
    index = {label: k for k, label in enumerate(classes)}
    box = padded_box(X, pad=0.05)
    gx, gy, grid = _grid(box)
    regions, train, validation = [], [], []
    folds = int(min(5, np.min(np.unique(y, return_counts=True)[1])))
    min_train_fold = len(y) - int(np.ceil(len(y) / folds)) if folds >= 2 else 0
    for k in ks:
        model = clone(estimator)
        final_estimator(model).set_params(n_neighbors=int(k))
        model = estimator if k == final_estimator(estimator).n_neighbors else model.fit(X, y)
        regions.append(np.vectorize(index.get)(model.predict(grid)).reshape(GRID, GRID).astype(np.min_scalar_type(len(classes))))
        train.append(float(model.score(X, y)))
        if folds >= 2 and int(k) <= min_train_fold:
            validation.append(float(np.mean(cross_val_score(clone(model), X, y, cv=folds))))
        else:
            validation.append(float("nan"))
    fig = go.Figure()

    def left(t: int) -> list:
        return [go.Heatmap(x=gx, y=gy, z=regions[t], zmin=0, zmax=max(len(classes) - 1, 1),
                           colorscale=_class_scale(len(classes)), showscale=False, hoverinfo="skip",
                           name="Predicted class", uid="KNN_REGIONS")]

    for trace in left(0):
        fig.add_trace(trace)
    _points(fig, X, y, classes)
    current_k = int(final_estimator(estimator).n_neighbors)
    if current_k in ks:
        at = ks.index(current_k)
        fig.add_trace(go.Scatter(x=[current_k], y=[validation[at]], mode="markers", name=f"Estimator k = {current_k}",
                                 marker=dict(symbol="star", size=15, color="#ffd166", line=dict(color="#111", width=1)),
                                 xaxis="x2", yaxis="y2", hoverinfo="skip", uid="KNN_ESTIMATOR"))

    def right(t: int) -> list[go.Scatter]:
        return [
            go.Scatter(x=ks[: t + 1], y=train[: t + 1], mode="lines+markers", name="Training accuracy",
                       line=dict(color="#00cc96", width=2.5), xaxis="x2", yaxis="y2",
                       hovertemplate="k=%{x}<br>training accuracy=%{y:.3f}<extra></extra>", uid="KNN_TRAIN"),
            go.Scatter(x=ks[: t + 1], y=validation[: t + 1], mode="lines+markers", name=f"{folds}-fold CV accuracy",
                       line=dict(color="#ef553b", width=2.5), xaxis="x2", yaxis="y2",
                       hovertemplate="k=%{x}<br>CV accuracy=%{y:.3f}<extra></extra>", uid="KNN_CV"),
        ]

    first_right = len(fig.data)
    for trace in right(0):
        fig.add_trace(trace)
    animated = [0, first_right, first_right + 1]
    equations = [
        r"$\hat y(x)=\arg\max_c\ \#\{\,i\in N_k(x): y_i=c\,\}$",
        rf"$N_k(x)=\text{{the }}k\text{{ training points nearest to }}x\ \ (\text{{{final_estimator(estimator).metric}}}\ \text{{distance}})$",
    ]

    def state(t: int) -> str:
        return (
            rf"$k={ks[t]}:\quad \text{{training accuracy}}={fmt(train[t], dec)},\quad "
            rf"\text{{cross-validated accuracy}}={fmt(validation[t], dec)}$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=frame_updates([*left(t), *right(t)]), traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(len(ks))
    ]
    best = int(np.nanargmax(validation))
    finish_layout(
        fig,
        title=title,
        subtitle=f"Small k follows every point; large k smooths the boundary · best cross-validated k = {ks[best]}",
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(ks))],
        slider_labels=[str(k) for k in ks],
        slider_prefix="k = ",
        frame_duration=frame_duration,
        feature_names=feature_names[:2],
        left_ranges=box,
        right_axes={"x": dict(title="k (neighbours)", range=[min(ks) - 0.5, max(ks) + 0.5]),
                    "y": dict(title="accuracy", range=[0, 1.04])},
        equal_scale=False,
        theme=theme,
    )
    record(fig, KNN_META_KEY, {"ks": list(ks), "training_accuracy": train, "cv_accuracy": validation,
                               "cv_folds": folds, "best_k": ks[best], "estimator_k": current_k})
    return fig


def build_svm_figure(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    Cs: np.ndarray,
    feature_names: list[str],
    title: str,
    dec: int = 3,
    frame_duration: int = 400,
    theme: str | None = None,
) -> go.Figure:
    """Boundary, margins, and support vectors for every C (left); support vectors and accuracy per C (right)."""
    from sklearn.base import clone

    classes = list(estimator.classes_)
    box = padded_box(X, pad=0.05)
    gx, gy, grid = _grid(box, size=86)
    states = []
    for value in Cs:
        model = clone(estimator)
        final_estimator(model).set_params(C=float(value))
        model = estimator if value == final_estimator(estimator).C else model.fit(X, y)
        svc = final_estimator(model)
        decision = model.decision_function(grid).reshape(len(gy), len(gx)).astype(np.float32)
        margin = None
        if svc.kernel == "linear":
            margin = float(2.0 / np.linalg.norm(svc.coef_[0]))
        states.append({
            "decision": decision, "support": X[svc.support_], "count": int(len(svc.support_)),
            "accuracy": float(model.score(X, y)), "margin": margin,
        })
    limit = float(max(np.abs(s["decision"]).max() for s in states))
    fig = go.Figure()

    def left(t: int) -> list:
        s = states[t]
        return [
            go.Contour(x=gx, y=gy, z=s["decision"], zmin=-limit, zmax=limit,
                       colorscale=[[0, rgba(color(0), 0.45)], [0.5, "rgba(0,0,0,0)"], [1, rgba(color(1), 0.45)]],
                       contours=dict(coloring="heatmap", start=-1, end=1, size=1, showlabels=True),
                       autocontour=False, line=dict(width=2, color="#ffd166"), showscale=False,
                       hoverinfo="skip", name="f(x) and margins", uid="SVM_FIELD"),
            go.Scatter(x=s["support"][:, 0], y=s["support"][:, 1], mode="markers", name="Support vectors",
                       marker=dict(size=13, symbol="circle-open", color="#ffffff", line=dict(width=2)),
                       hoverinfo="skip", uid="SVM_SUPPORT"),
        ]

    for trace in left(0):
        fig.add_trace(trace)
    _points(fig, X, y, classes)
    counts = [s["count"] for s in states]
    accuracy = [s["accuracy"] for s in states]

    def right(t: int) -> list[go.Scatter]:
        return [
            go.Scatter(x=Cs[: t + 1], y=[c / len(X) for c in counts[: t + 1]], mode="lines+markers",
                       name="Support vectors / n", line=dict(color="#ab63fa", width=2.5), xaxis="x2", yaxis="y2",
                       hovertemplate="C=%{x:.3g}<br>fraction=%{y:.3f}<extra></extra>", uid="SVM_COUNT"),
            go.Scatter(x=Cs[: t + 1], y=accuracy[: t + 1], mode="lines+markers", name="Training accuracy",
                       line=dict(color="#00cc96", width=2.5), xaxis="x2", yaxis="y2",
                       hovertemplate="C=%{x:.3g}<br>accuracy=%{y:.3f}<extra></extra>", uid="SVM_ACCURACY"),
        ]

    first_right = len(fig.data)
    for trace in right(0):
        fig.add_trace(trace)
    animated = [0, 1, first_right, first_right + 1]
    kernel = str(final_estimator(estimator).kernel)
    equations = [
        r"$\min_{w,b,\xi}\ \frac12\lVert w\rVert^2+C\sum_i\xi_i\quad\text{s.t.}\quad y_i f(x_i)\ge1-\xi_i,\ \xi_i\ge0$",
        rf"$f(x)=\sum_{{i\in SV}}\alpha_i y_i K(x_i,x)+b,\qquad K=\text{{{kernel}}}$",
    ]

    def state(t: int) -> str:
        s = states[t]
        width = rf",\quad \text{{margin width}}\ \frac{{2}}{{\lVert w\rVert}}={fmt(s['margin'], dec)}" if s["margin"] else ""
        return (
            rf"$C={Cs[t]:.3g}:\quad {s['count']}\ \text{{support vectors}},\quad "
            rf"\text{{training accuracy}}={fmt(s['accuracy'], dec)}{width}$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=frame_updates([*left(t), *right(t)]), traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(len(Cs))
    ]
    finish_layout(
        fig,
        title=title,
        subtitle=f"C rises to the estimator's C = {float(final_estimator(estimator).C):.3g} · small C: wide margin, many violations",
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(Cs))],
        slider_labels=[f"{value:.3g}" for value in Cs],
        slider_prefix="C = ",
        frame_duration=frame_duration,
        feature_names=feature_names[:2],
        left_ranges=box,
        right_axes={"x": dict(title="C", type="log", range=[float(np.log10(Cs[0])) - 0.1, float(np.log10(Cs[-1])) + 0.1]),
                    "y": dict(title="value", range=[0, 1.04])},
        equal_scale=kernel == "linear",
        theme=theme,
    )
    record(fig, SVM_META_KEY, {
        "Cs": [float(v) for v in Cs], "support_vectors": counts, "training_accuracy": accuracy,
        "margin_width": [s["margin"] for s in states], "kernel": kernel,
        "final_matches_estimator": bool(counts[-1] == len(final_estimator(estimator).support_)),
    })
    return fig


__all__ = ["KNN_META_KEY", "SVM_META_KEY", "build_knn_figure", "build_svm_figure"]
