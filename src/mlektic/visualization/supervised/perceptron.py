r"""The perceptron rule, one mistake at a time.

The perceptron predicts :math:`\operatorname{sign}(w^\top x+b)` and changes
only when it is wrong: a misclassified point moves the boundary towards
itself, :math:`w\leftarrow w+\eta\,y_i x_i,\ b\leftarrow b+\eta\,y_i` with
:math:`y_i\in\{-1,+1\}`.  On separable data it stops after finitely many
updates (Novikoff: at most :math:`(R/\gamma)^2`).

The lesson feeds a clone of the estimator one point at a time with
``partial_fit``, so every update is scikit-learn's own, and keeps the frames
where the weights changed.  It stops after an epoch without mistakes or after
the requested number of epochs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import (
    annotation_rows,
    clip_half_plane,
    closed,
    color,
    finish_layout,
    fmt,
    padded_box,
    record,
    rgba,
)

PERCEPTRON_META_KEY = "mlektic_perceptron"


def replay_perceptron(estimator: Any, X: np.ndarray, y: np.ndarray, *, epochs: int,
                      random_state: int | None) -> dict[str, Any]:
    """Every weight change of a clone trained with one-sample ``partial_fit`` calls."""
    from sklearn.base import clone

    model = clone(estimator)
    classes = np.unique(y)
    rng = np.random.default_rng(random_state)
    shuffle = bool(getattr(estimator, "shuffle", True))
    weights, bias = np.zeros(X.shape[1]), 0.0
    updates = [{"w": weights, "b": bias, "point": None, "epoch": 0, "mistakes": int(np.sum(_wrong(weights, bias, X, y, classes)))}]
    per_epoch = []
    converged = False
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X)) if shuffle else np.arange(len(X))
        changed = 0
        for i in order:
            model.partial_fit(X[i : i + 1], y[i : i + 1], classes=classes)
            new_w, new_b = model.coef_[0].copy(), float(model.intercept_[0])
            if not (np.array_equal(new_w, weights) and new_b == bias):
                changed += 1
                weights, bias = new_w, new_b
                updates.append({"w": weights, "b": bias, "point": int(i), "epoch": epoch,
                                "mistakes": int(np.sum(_wrong(weights, bias, X, y, classes)))})
        per_epoch.append(changed)
        if changed == 0:
            converged = True
            break
    return {"updates": updates, "updates_per_epoch": per_epoch, "converged": converged, "model": model,
            "classes": classes}


def _wrong(w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    signed = np.where(y == classes[1], 1.0, -1.0)
    return signed * (X @ w + b) <= 0


def _subsample(count: int, limit: int) -> list[int]:
    if count <= limit:
        return list(range(count))
    return sorted(set(np.round(np.linspace(0, count - 1, limit)).astype(int).tolist()))


def build_perceptron_figure(
    run: dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    *,
    eta: float,
    max_frames: int,
    feature_names: list[str],
    title: str,
    dec: int = 3,
    frame_duration: int = 350,
    theme: str | None = None,
) -> go.Figure:
    """Boundary and positive half-plane after every update (left); mistakes on the data per update (right)."""
    updates, classes = run["updates"], run["classes"]
    shown = _subsample(len(updates), max_frames)
    box = padded_box(X, pad=0.08)
    (x0, x1), (y0, y1) = box
    rectangle = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)

    def boundary(w: np.ndarray, b: float) -> tuple[list, list]:
        if np.allclose(w, 0):
            return [None], [None]
        # Where the line w·p + b = 0 crosses the rectangle's edges.
        hits = []
        for start, end in zip(rectangle, np.roll(rectangle, -1, axis=0)):
            denominator = w @ (end - start)
            if abs(denominator) < 1e-12:
                continue
            t = -(w @ start + b) / denominator
            if -1e-9 <= t <= 1 + 1e-9:
                hits.append(start + t * (end - start))
        if len(hits) < 2:
            return [None], [None]
        first = hits[0]
        last = max(hits, key=lambda point: float(np.linalg.norm(point - first)))
        return [float(first[0]), float(last[0])], [float(first[1]), float(last[1])]

    def positive(w: np.ndarray, b: float) -> tuple[list, list]:
        if np.allclose(w, 0):
            return [None], [None]
        return closed(clip_half_plane(rectangle, -w, b))

    fig = go.Figure()

    def left(t: int) -> list[go.Scatter]:
        u = updates[t]
        previous = updates[t - 1] if t > 0 else u
        px, py = positive(u["w"], u["b"])
        bx, by = boundary(u["w"], u["b"])
        ox, oy = boundary(previous["w"], previous["b"]) if t > 0 else ([None], [None])
        point = [None] if u["point"] is None else [X[u["point"], 0]]
        point_y = [None] if u["point"] is None else [X[u["point"], 1]]
        wrong = _wrong(u["w"], u["b"], X, y, classes)
        return [
            go.Scatter(x=px, y=py, mode="lines", fill="toself", fillcolor=rgba(color(1), 0.16),
                       line=dict(width=0), name=f"Predicted {classes[1]}", hoverinfo="skip", uid="PERCEPTRON_SIDE"),
            go.Scatter(x=ox, y=oy, mode="lines", line=dict(color="rgba(220,220,220,0.6)", dash="dot", width=2),
                       name="Previous boundary", hoverinfo="skip", uid="PERCEPTRON_BEFORE"),
            go.Scatter(x=bx, y=by, mode="lines", line=dict(color="#ffd166", width=3), name="wᵀx + b = 0",
                       hoverinfo="skip", uid="PERCEPTRON_BOUNDARY"),
            go.Scatter(x=X[wrong, 0], y=X[wrong, 1], mode="markers", name="Misclassified",
                       marker=dict(symbol="circle-open", size=12, color="#ef553b", line=dict(width=2)),
                       hoverinfo="skip", uid="PERCEPTRON_WRONG"),
            go.Scatter(x=point, y=point_y, mode="markers", name="Update point",
                       marker=dict(symbol="star", size=17, color="#ffd166", line=dict(color="#111", width=1)),
                       hoverinfo="skip", uid="PERCEPTRON_POINT"),
        ]

    for trace in left(shown[0]):
        fig.add_trace(trace)
    for k, label in enumerate(classes):
        members = y == label
        fig.add_trace(go.Scatter(x=X[members, 0], y=X[members, 1], mode="markers", name=f"class {label}",
                                 marker=dict(size=7, color=color(k), line=dict(color="rgba(0,0,0,0.4)", width=0.6)),
                                 hovertemplate=f"class {label}<br>(%{{x:.3f}}, %{{y:.3f}})<extra></extra>",
                                 uid=f"PERCEPTRON_DATA_{k}"))
    mistakes = [u["mistakes"] for u in updates]

    def right(t: int) -> list[go.Scatter]:
        return [go.Scatter(x=list(range(t + 1)), y=mistakes[: t + 1], mode="lines", name="Errors on the data",
                           line=dict(color="#ef553b", width=2.5), xaxis="x2", yaxis="y2",
                           hovertemplate="update %{x}<br>%{y} misclassified<extra></extra>", uid="PERCEPTRON_MISTAKES")]

    first_right = len(fig.data)
    for trace in right(shown[0]):
        fig.add_trace(trace)
    animated = [0, 1, 2, 3, 4, first_right]
    equations = [
        r"$\hat y(x)=\operatorname{sign}(w^\top x+b),\qquad \text{if } y_i(w^\top x_i+b)\le0:\ "
        rf"w\leftarrow w+\eta\,y_i x_i,\ \ b\leftarrow b+\eta\,y_i\quad(\eta={eta:g})$",
        r"$\text{separable data: at most }(R/\gamma)^2\ \text{updates}\quad"
        r"(R=\max_i\lVert x_i\rVert,\ \gamma=\text{best margin})$",
    ]

    def state(t: int) -> str:
        u = updates[t]
        head = r"\text{start}" if u["point"] is None else rf"\text{{update}}\ {t}\ (\text{{epoch}}\ {u['epoch']})"
        return (
            rf"${head}:\quad w=({fmt(u['w'][0], dec)},\,{fmt(u['w'][1], dec)}),\ b={fmt(u['b'], dec)};\quad "
            rf"{u['mistakes']}\ \text{{of}}\ {len(X)}\ \text{{misclassified}}$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=[*left(t), *right(t)], traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in shown
    ]
    epochs = len(run["updates_per_epoch"])
    ending = (f"converged: epoch {epochs} made no update" if run["converged"]
              else f"stopped after {epochs} epochs without converging")
    finish_layout(
        fig,
        title=title,
        subtitle=f"{len(updates) - 1} updates by scikit-learn's partial_fit, one point at a time · {ending}",
        annotations=[*equations, state(shown[0])],
        frame_names=[str(t) for t in shown],
        slider_labels=[str(t) for t in shown],
        slider_prefix="Update: ",
        frame_duration=frame_duration,
        feature_names=feature_names[:2],
        left_ranges=box,
        right_axes={"x": dict(title="update", range=[0, max(len(updates) - 1, 1)]),
                    "y": dict(title="points misclassified", range=[0, max(max(mistakes), 1) * 1.05])},
        theme=theme,
    )
    record(fig, PERCEPTRON_META_KEY, {
        "updates": len(updates) - 1, "updates_per_epoch": run["updates_per_epoch"], "converged": run["converged"],
        "misclassified": mistakes, "frames": shown, "final_coef": updates[-1]["w"].tolist(),
        "final_intercept": updates[-1]["b"],
    })
    return fig


__all__ = ["PERCEPTRON_META_KEY", "build_perceptron_figure", "replay_perceptron"]
