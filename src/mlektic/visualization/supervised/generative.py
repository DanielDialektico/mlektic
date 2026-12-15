r"""Gaussian class models (LDA, QDA, Gaussian naive Bayes) fitted on a growing sample.

All three classify with Bayes' rule over a Gaussian per class,
:math:`\hat y(x)=\arg\max_k\ \pi_k\,\mathcal N(x;\mu_k,\Sigma_k)`, and differ
only in what they let :math:`\Sigma_k` be: one shared matrix (LDA, a linear
boundary), one matrix per class (QDA, a quadratic boundary), or a diagonal
matrix per class (naive Bayes: the features independent within a class).

Their fit is closed-form, so the lesson shows what the estimates are made of:
every frame refits a clone of the estimator on the first :math:`m` points of a
class-balanced order, and the last frame uses all of them, which is the
estimator's own fit.  The ellipses are the 1σ and 2σ contours of each class
Gaussian; the regions are the clone's predictions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from .._lesson_pipeline import final_estimator, model_matrix, plane_inverse, preprocessing
from ..lesson_common import (
    annotation_rows,
    closed,
    color,
    ellipse,
    finish_layout,
    fmt,
    frame_updates,
    padded_box,
    record,
    rgba,
)

GAUSSIAN_META_KEY = "mlektic_gaussian_classifier"
GRID = 110
KINDS = {
    "LinearDiscriminantAnalysis": "LDA",
    "QuadraticDiscriminantAnalysis": "QDA",
    "GaussianNB": "Gaussian naive Bayes",
}


def balanced_order(y: np.ndarray, random_state: int | None) -> np.ndarray:
    """Row indices that alternate between the classes, each class shuffled."""
    rng = np.random.default_rng(random_state)
    queues = [list(rng.permutation(np.flatnonzero(y == label))) for label in np.unique(y)]
    order = []
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.pop(0))
    return np.asarray(order)


def gaussian_parameters(model: Any) -> tuple[np.ndarray, list[np.ndarray]]:
    """Class means and covariance matrices of a fitted LDA, QDA, or GaussianNB."""
    kind = type(model).__name__
    if kind == "GaussianNB":
        return np.asarray(model.theta_), [np.diag(v) for v in model.var_]
    if kind == "LinearDiscriminantAnalysis":
        return np.asarray(model.means_), [np.asarray(model.covariance_)] * len(model.classes_)
    return np.asarray(model.means_), [np.asarray(c) for c in model.covariance_]


def _with_covariance(estimator: Any) -> Any:
    from sklearn.base import clone

    model = clone(estimator)
    if "store_covariance" in final_estimator(model).get_params():
        final_estimator(model).set_params(store_covariance=True)
    return model


def build_gaussian_figure(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    sizes: list[int],
    order: np.ndarray,
    feature_names: list[str],
    title: str,
    dec: int = 3,
    frame_duration: int = 400,
    theme: str | None = None,
) -> go.Figure:
    """Class Gaussians and regions on the first m points (left); accuracy against m (right)."""
    fitted = final_estimator(estimator)
    kind = KINDS[type(fitted).__name__]
    classes = list(estimator.classes_)
    index = {label: k for k, label in enumerate(classes)}
    box = padded_box(X, pad=0.05)
    gx = np.linspace(*box[0], GRID, dtype=np.float32)
    gy = np.linspace(*box[1], GRID, dtype=np.float32)
    grid = np.column_stack([np.tile(gx, GRID), np.repeat(gy, GRID)])
    states = []
    for m in sizes:
        rows = order[:m]
        model = _with_covariance(estimator).fit(X[rows], y[rows])
        means, covariances = gaussian_parameters(final_estimator(model))
        inverse = plane_inverse(model, X[rows], model_matrix(model, X[rows]))
        if m == len(X):
            model = estimator
        states.append({
            "m": m, "rows": rows, "means": means, "covariances": covariances, "inverse": inverse,
            "regions": np.vectorize(index.get)(model.predict(grid)).reshape(GRID, GRID).astype(np.min_scalar_type(len(classes))),
            "seen": float(model.score(X[rows], y[rows])), "all": float(model.score(X, y)),
        })
    show_geometry = preprocessing(estimator) is None or all(s["inverse"] is not None for s in states)
    count = len(classes)
    scale = ([[0, rgba(color(0), 0.28)], [1, rgba(color(0), 0.28)]] if count == 1
             else [[k / (count - 1), rgba(color(k), 0.28)] for k in range(count)])
    fig = go.Figure()

    def left(t: int) -> list:
        s = states[t]
        traces: list = [go.Heatmap(x=gx, y=gy, z=s["regions"], zmin=0, zmax=max(count - 1, 1), colorscale=scale,
                                   showscale=False, hoverinfo="skip", name="Predicted class", uid="GAUSS_REGIONS")]
        for k, label in enumerate(classes):
            members = s["rows"][y[s["rows"]] == label]
            traces.append(go.Scatter(x=X[members, 0], y=X[members, 1], mode="markers", name=f"class {label}",
                                     marker=dict(size=7, color=color(k), line=dict(color="rgba(0,0,0,0.45)", width=0.6)),
                                     hovertemplate=f"class {label}<br>(%{{x:.3f}}, %{{y:.3f}})<extra></extra>",
                                     uid=f"GAUSS_POINTS_{k}"))
        inverse = s["inverse"]
        if not show_geometry:
            return traces
        means = s["means"] if inverse is None else inverse(s["means"])
        for k in range(count):
            rings = [ellipse(s["means"][k], s["covariances"][k], r) for r in (1.0, 2.0)]
            if inverse is not None:
                rings = [inverse(ring) for ring in rings]
            xs, ys = closed(rings[0])
            xs2, ys2 = closed(rings[1])
            traces.append(go.Scatter(x=[*np.round(xs, 5), None, *np.round(xs2, 5)],
                                     y=[*np.round(ys, 5), None, *np.round(ys2, 5)], mode="lines",
                                     line=dict(color=color(k), width=2), showlegend=k == 0,
                                     name="1σ and 2σ contours", hoverinfo="skip", uid=f"GAUSS_ELLIPSE_{k}"))
        traces.append(go.Scatter(x=means[:, 0], y=means[:, 1], mode="markers", name="Class means μₖ",
                                 marker=dict(symbol="x", size=13, color=[color(k) for k in range(count)],
                                             line=dict(color="#111", width=1.5)),
                                 hovertemplate="μ=(%{x:.3f}, %{y:.3f})<extra></extra>", uid="GAUSS_MEANS"))
        return traces

    fig.add_trace(go.Scatter(x=X[:, 0], y=X[:, 1], mode="markers", name="Not yet used",
                             marker=dict(size=5, color="rgba(170,170,170,0.35)"), hoverinfo="skip",
                             uid="GAUSS_UNSEEN"))
    for trace in left(0):
        fig.add_trace(trace)
    first_left = 1
    left_count = len(fig.data) - first_left

    def right(t: int) -> list[go.Scatter]:
        ms = [s["m"] for s in states[: t + 1]]
        return [
            go.Scatter(x=ms, y=[s["seen"] for s in states[: t + 1]], mode="lines+markers", name="Accuracy on the m used",
                       line=dict(color="#00cc96", width=2.5), xaxis="x2", yaxis="y2",
                       hovertemplate="m=%{x}<br>accuracy=%{y:.3f}<extra></extra>", uid="GAUSS_SEEN"),
            go.Scatter(x=ms, y=[s["all"] for s in states[: t + 1]], mode="lines+markers", name="Accuracy on all n",
                       line=dict(color="#ef553b", width=2.5), xaxis="x2", yaxis="y2",
                       hovertemplate="m=%{x}<br>accuracy=%{y:.3f}<extra></extra>", uid="GAUSS_ALL"),
        ]

    first_right = len(fig.data)
    for trace in right(0):
        fig.add_trace(trace)
    animated = [*range(first_left, first_left + left_count), first_right, first_right + 1]
    covariance = {
        "LDA": r"\Sigma_k=\Sigma\ \text{(one pooled matrix: linear boundaries)}",
        "QDA": r"\Sigma_k\ \text{one per class (quadratic boundaries)}",
        "Gaussian naive Bayes": r"\Sigma_k=\mathrm{diag}(\sigma_{k1}^2,\sigma_{k2}^2)\ \text{(features independent within a class)}",
    }[kind]
    equations = [
        r"$\hat y(x)=\arg\max_k\ \pi_k\,\mathcal N(x;\mu_k,\Sigma_k),\qquad "
        r"\hat\pi_k=\frac{n_k}{m},\ \ \hat\mu_k=\frac{1}{n_k}\sum_{y_i=k}x_i$",
        rf"${covariance}$",
    ]

    def state(t: int) -> str:
        s = states[t]
        return (
            rf"$m={s['m']}\ \text{{points}}:\quad \text{{accuracy on them}}={fmt(s['seen'], dec)},\quad "
            rf"\text{{on all }}n={len(X)}:\ {fmt(s['all'], dec)}$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=frame_updates([*left(t), *right(t)]), traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(len(states))
    ]
    finish_layout(
        fig,
        title=title,
        subtitle=f"{kind} refitted on the first m points of a class-balanced order · the last frame is the estimator's fit",
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(states))],
        slider_labels=[str(s["m"]) for s in states],
        slider_prefix="m = ",
        frame_duration=frame_duration,
        feature_names=feature_names[:2],
        left_ranges=box,
        right_axes={"x": dict(title="points used (m)", range=[0, len(X) * 1.02]),
                    "y": dict(title="accuracy", range=[0, 1.04])},
        theme=theme,
    )
    final_means = np.asarray(fitted.theta_ if hasattr(fitted, "theta_") else fitted.means_)
    matches = len(states[-1]["rows"]) == len(X) and np.allclose(states[-1]["means"], final_means)
    record(fig, GAUSSIAN_META_KEY, {
        "model": kind, "sizes": [s["m"] for s in states], "accuracy_used": [s["seen"] for s in states],
        "accuracy_all": [s["all"] for s in states], "final_matches_estimator": bool(matches),
    })
    return fig


__all__ = ["GAUSSIAN_META_KEY", "KINDS", "balanced_order", "build_gaussian_figure", "gaussian_parameters"]
