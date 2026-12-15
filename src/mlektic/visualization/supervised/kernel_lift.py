r"""A kernel SVM's boundary as a flat cut through a lifted surface.

A kernel SVM is linear in the kernel's feature space:
:math:`f(x)=\sum_i\alpha_i y_i K(x_i,x)+b=\langle w,\varphi(x)\rangle+b`.  Lifting
every input point to the height :math:`f(x)` turns that hyperplane into a
surface over the input plane, and the curved boundary in the plane is where
the surface crosses height 0; the margins are where it crosses :math:`\pm1`.
The lesson raises the points and the surface from the plane to their heights,
then turns the camera so the cut can be seen from the side.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from .._lesson_pipeline import final_estimator
from ..lesson_common import annotation_rows, color, fmt, padded_box, record, rgba
from ..theme import get_base_layout, get_legend_props, get_sliders, get_updatemenus

LIFT_META_KEY = "mlektic_svm_lift"
GRID = 60


def _plane(gx: np.ndarray, gy: np.ndarray, height: float, fill: str, name: str, uid: str, show: bool,
           opacity: float) -> go.Surface:
    return go.Surface(x=gx[[0, -1]], y=gy[[0, -1]], z=np.full((2, 2), height, dtype=np.float32), colorscale=[[0, fill], [1, fill]],
                      showscale=False, opacity=opacity, name=name, showlegend=show, hoverinfo="skip", uid=uid)


def build_svm_lift_figure(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    lift_frames: int,
    reduced_motion: bool = False,
    turn_frames: int,
    feature_names: list[str],
    title: str,
    dec: int = 3,
    frame_duration: int = 120,
    theme: str | None = None,
) -> go.Figure:
    """Points and the decision surface rising to f(x), with the planes f = 0 and f = ±1."""
    classes = list(estimator.classes_)
    box = padded_box(X, pad=0.05)
    gx = np.linspace(*box[0], GRID, dtype=np.float32)
    gy = np.linspace(*box[1], GRID, dtype=np.float32)
    grid = np.column_stack([np.tile(gx, GRID), np.repeat(gy, GRID)])
    surface = estimator.decision_function(grid).reshape(GRID, GRID).astype(np.float32)
    heights = estimator.decision_function(X)
    support = np.zeros(len(X), dtype=bool)
    support[final_estimator(estimator).support_] = True
    reach = float(max(np.abs(surface).max(), np.abs(heights).max(), 1.2)) * 1.05
    lifts = np.linspace(0.0, 1.0, lift_frames).tolist()
    # Turn from above-and-diagonal to a low side view, where the cut at height 0 is a line.
    angles = np.linspace(np.pi / 4, np.pi / 4 + 1.4, turn_frames + 1)[1:].tolist()
    schedule = [(t, np.pi / 4, 0.9) for t in lifts] + [(1.0, a, 0.9 - 0.7 * (i + 1) / len(angles))
                                                  for i, a in enumerate(angles)]

    def camera(angle: float, z: float) -> dict:
        return dict(eye=dict(x=1.2 * np.cos(angle), y=1.2 * np.sin(angle), z=z))

    def traces(t: float) -> list:
        out = [go.Surface(x=gx, y=gy, z=t * surface, cmin=-reach, cmax=reach,
                          colorscale=[[0, rgba(color(0), 0.9)], [0.5, "rgba(235,235,235,0.6)"], [1, rgba(color(1), 0.9)]],
                          showscale=False, opacity=0.4, name="Lifted surface z = f(x)", showlegend=True,
                          contours=dict(z=dict(show=t > 0.999, start=-1, end=1, size=1, color="#ffd166", width=4)),
                          hoverinfo="skip", uid="LIFT_SURFACE")]
        for k, label in enumerate(classes):
            members = y == label
            out.append(go.Scatter3d(
                x=X[members, 0], y=X[members, 1], z=t * heights[members], mode="markers", name=f"class {label}",
                marker=dict(size=[8 if s else 4.5 for s in support[members]], color=color(k),
                            line=dict(color="#111111", width=1)),
                hovertemplate=f"class {label}<br>f(x)=%{{customdata:.3f}}<extra></extra>",
                customdata=heights[members], uid=f"LIFT_POINTS_{k}"))
        return out

    fig = go.Figure()
    for trace in traces(schedule[0][0]):
        fig.add_trace(trace)
    fig.add_trace(_plane(gx, gy, 0.0, "rgba(255,209,102,1)", "Plane f = 0 (the boundary)", "LIFT_ZERO", True, 0.35))
    for height in (-1.0, 1.0):
        fig.add_trace(_plane(gx, gy, height, "rgba(200,200,200,1)", "Planes f = ±1 (the margins)",
                             f"LIFT_MARGIN_{int(height)}", height > 0, 0.12))
    animated = list(range(1 + len(classes)))
    kernel = str(final_estimator(estimator).kernel)
    equations = [
        r"$f(x)=\sum_{i\in SV}\alpha_i y_i K(x_i,x)+b=\langle w,\varphi(x)\rangle+b"
        rf"\qquad K=\text{{{kernel}}}$",
        r"$z=f(x):\quad \text{boundary}=\{f=0\},\ \ \text{margins}=\{f=\pm1\}$",
    ]
    accuracy = float(estimator.score(X, y))

    def state(t: float) -> str:
        return (
            rf"$z=t\,f(x),\ t={fmt(t, 2)}:\quad {int(support.sum())}\ \text{{support vectors}},\quad "
            rf"\text{{training accuracy}}={fmt(accuracy, dec)}$"
        )

    def updates(t):
        return [
            go.Surface(z=t * surface, contours=dict(z=dict(show=t > 0.999))),
            *(go.Scatter3d(z=t * heights[y == label]) for label in classes),
        ]

    fig.frames = [
        # Inherit the fully raised surface even when jumping directly to a
        # camera angle. Static export consumes the final frame without Plotly.js.
        go.Frame(name=str(i), baseframe=str(lift_frames - 1) if i >= lift_frames else None,
                 data=updates(t) if i < lift_frames or reduced_motion else [],
                 traces=animated if i < lift_frames or reduced_motion else [],
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme),
                                  scene=dict(camera=camera(angle, z))))
        for i, (t, angle, z) in enumerate(schedule)
    ]
    sliders = get_sliders(len(schedule), theme=theme)
    for i, step in enumerate(sliders[0]["steps"]):
        step["args"][0] = [str(i)]
        step["label"] = f"{schedule[i][0]:.2f}" if i < lift_frames else f"turn {i - lift_frames + 1}"
    sliders[0]["currentvalue"]["prefix"] = "Lift: "
    fig.update_layout(
        **get_base_layout(f"{title}<br><span style='font-size:12px'>The curved boundary is the flat cut f(x) = 0 "
                          f"through the lifted surface · C = {float(final_estimator(estimator).C):.3g}</span>", margin_t=190,
                          theme=theme),
        annotations=annotation_rows([*equations, state(0.0)], theme=theme),
        sliders=sliders,
        updatemenus=get_updatemenus(frame_duration, theme=theme),
        legend={**get_legend_props(theme=theme), "x": 0.0, "y": 0.86, "xanchor": "left", "yanchor": "top",
                "font": {"size": 11}},
        scene=dict(
            domain=dict(x=[0.16, 1.0], y=[0.0, 0.88]),
            xaxis=dict(title=feature_names[0], range=box[0]),
            yaxis=dict(title=feature_names[1], range=box[1]),
            zaxis=dict(title="f(x)", range=[-reach, reach]),
            aspectmode="manual", aspectratio=dict(x=1.2, y=1.2, z=0.8),
            camera=camera(np.pi / 4, 0.9),
        ),
    )
    record(fig, LIFT_META_KEY, {
        "kernel": kernel, "support_vectors": int(support.sum()), "training_accuracy": accuracy,
        "heights": heights.tolist(), "lift_frames": lift_frames, "turn_frames": turn_frames,
    })
    return fig


__all__ = ["LIFT_META_KEY", "build_svm_lift_figure"]
