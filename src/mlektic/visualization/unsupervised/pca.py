r"""PCA as the direction of largest variance.

A unit direction :math:`w=(\cos\varphi,\sin\varphi)` turns through the
centred data; each point projects onto it, and the variance of the
projections is

.. math::

    \operatorname{Var}(z)=w^\top S\,w=\lambda_1\cos^2(\varphi-\varphi_1)
    +\lambda_2\sin^2(\varphi-\varphi_1),

where :math:`S` is the sample covariance (``n − 1`` in the denominator, as in
scikit-learn) with eigenvalues :math:`\lambda_1\ge\lambda_2`.  The sweep starts
at the second principal direction, where the variance is smallest and the
squared distance to the line largest, and turns a quarter turn to the first,
where the variance is :math:`\lambda_1`: the estimator's
``explained_variance_[0]``.  At every angle variance plus mean squared
distance is the total variance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import annotation_rows, finish_layout, fmt, padded_box, record

PCA_META_KEY = "mlektic_pca"


def principal_axes(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, eigenvalues (descending), and eigenvectors (columns) of the sample covariance."""
    mean = X.mean(axis=0)
    covariance = np.cov(X, rowvar=False, ddof=1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    return mean, values[order], vectors[:, order]


def build_pca_figure(
    X: np.ndarray,
    *,
    estimator: Any,
    feature_names: list[str],
    title: str,
    frames: int = 46,
    dec: int = 3,
    frame_duration: int = 90,
    theme: str | None = None,
) -> go.Figure:
    """The turning direction with its projections, and the projected variance per angle."""
    mean, values, vectors = principal_axes(X)
    fitted_first = np.asarray(estimator.components_[0], dtype=float)
    # Orient the first direction as the estimator does, so the sweep ends on its arrow.
    first = vectors[:, 0] if vectors[:, 0] @ fitted_first >= 0 else -vectors[:, 0]
    second = np.array([-first[1], first[0]])
    phi1 = float(np.arctan2(first[1], first[0]))
    centred = X - mean
    total = float(values.sum())
    covariance = np.cov(X, rowvar=False, ddof=1)
    n = X.shape[0]

    angles = phi1 - np.pi / 2 + np.linspace(0.0, np.pi / 2, frames)
    box = padded_box(X, pad=0.12)
    reach = 1.5 * float(np.max(np.linalg.norm(centred, axis=1)))

    def direction(phi: float) -> np.ndarray:
        return np.array([np.cos(phi), np.sin(phi)])

    def variance(phi: float) -> float:
        w = direction(phi)
        return float(w @ covariance @ w)

    start_degrees = float(np.degrees(angles[0]) % 180.0)

    def degrees(phi: float) -> float:
        # Unwrapped from the start, so the sweep and its curve read left to right.
        return start_degrees + float(np.degrees(phi - angles[0]))

    def axis_trace(phi: float) -> go.Scatter:
        w = direction(phi)
        ends = np.array([mean - reach * w, mean + reach * w])
        return go.Scatter(x=ends[:, 0], y=ends[:, 1], mode="lines", name="Direction w", line=dict(width=3),
                          hoverinfo="skip", uid="MODEL_LINE")

    def projections(phi: float) -> tuple[go.Scatter, go.Scatter]:
        w = direction(phi)
        feet = mean + np.outer(centred @ w, w)
        xs = np.column_stack([X[:, 0], feet[:, 0], np.full(n, np.nan)]).ravel()
        ys = np.column_stack([X[:, 1], feet[:, 1], np.full(n, np.nan)]).ravel()
        segments = go.Scatter(x=[None if np.isnan(v) else float(v) for v in xs],
                              y=[None if np.isnan(v) else float(v) for v in ys], mode="lines",
                              line=dict(color="rgba(239,85,59,0.45)", width=1), hoverinfo="skip",
                              name="Distances", uid="PCA_RESIDUALS")
        points = go.Scatter(x=feet[:, 0], y=feet[:, 1], mode="markers", name="Projections",
                            marker=dict(size=5, color="#ef553b"), hoverinfo="skip", uid="PCA_PROJECTIONS")
        return segments, points

    sweep = np.linspace(angles[0], angles[0] + np.pi, 181)

    def swept(upto: int) -> go.Scatter:
        shown = angles[: upto + 1]
        return go.Scatter(x=[degrees(phi) for phi in shown], y=[variance(phi) for phi in shown], mode="lines",
                          line=dict(width=3), name="Var(z), swept", xaxis="x2", yaxis="y2", hoverinfo="skip",
                          uid="PCA_SWEPT")

    def current(t: int) -> go.Scatter:
        phi = angles[t]
        return go.Scatter(x=[degrees(phi)], y=[variance(phi)], mode="markers", showlegend=False,
                          marker=dict(size=12, color="#ef553b", line=dict(color="#ffffff", width=2)),
                          xaxis="x2", yaxis="y2", hovertemplate="φ=%{x:.1f}°<br>Var=%{y:.4f}<extra></extra>",
                          uid="PCA_CURRENT")

    def state(t: int) -> str:
        phi = angles[t]
        v = variance(phi)
        return (
            rf"$\varphi={degrees(phi):.1f}^\circ:\quad \operatorname{{Var}}(z)={fmt(v, dec)},\quad "
            rf"\frac{{1}}{{n-1}}\sum_i\lVert x_i-\hat x_i\rVert^2={fmt(total - v, dec)},\quad "
            rf"\text{{explained}}={100 * v / total:.1f}\%$"
        )

    equations = [
        r"$z_i=w^\top(x_i-\bar x),\quad w=(\cos\varphi,\ \sin\varphi),\quad "
        r"\operatorname{Var}(z)=w^\top S\,w$",
        rf"$\max_{{\lVert w\rVert=1}} w^\top S\,w=\lambda_1={fmt(values[0], dec)}\ \text{{at}}\ w=v_1,\qquad "
        rf"\lambda_2={fmt(values[1], dec)},\quad \lambda_1+\lambda_2={fmt(total, dec)}$",
    ]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=X[:, 0], y=X[:, 1], mode="markers", name="Data",
                             marker=dict(size=7, color="#8fb8de", line=dict(color="rgba(0,0,0,0.35)", width=0.6)),
                             hovertemplate="(%{x:.3f}, %{y:.3f})<extra></extra>"))
    segments, points = projections(angles[0])
    fig.add_trace(segments)
    fig.add_trace(points)
    fig.add_trace(axis_trace(angles[0]))
    for index, (vector, value) in enumerate(((first, values[0]), (second, values[1]))):
        tip = mean + 2.0 * np.sqrt(value) * vector
        fig.add_trace(go.Scatter(x=[mean[0], tip[0]], y=[mean[1], tip[1]], mode="lines+markers",
                                 name=f"PC{index + 1} (fitted)",
                                 line=dict(color="#ffd166" if index == 0 else "rgba(255,209,102,0.55)", width=2,
                                           dash="dash"),
                                 marker=dict(symbol=["circle", "arrow"], size=[1, 12], angleref="previous",
                                             color="#ffd166"),
                                 hoverinfo="skip", uid=f"PCA_PC{index + 1}"))
    fig.add_trace(go.Scatter(x=[degrees(phi) for phi in sweep], y=[variance(phi) for phi in sweep], mode="lines",
                             line=dict(color="rgba(160,160,160,0.6)", width=1.5, dash="dot"),
                             name="Var(z), every φ", xaxis="x2", yaxis="y2",
                             hovertemplate="φ=%{x:.1f}°<br>Var=%{y:.4f}<extra></extra>", uid="PCA_CURVE"))
    for value, label in ((values[0], "λ₁"), (values[1], "λ₂")):
        fig.add_trace(go.Scatter(x=[start_degrees, start_degrees + 180], y=[value, value], mode="lines+text", text=["", label],
                                 textposition="top left", line=dict(color="rgba(255,209,102,0.6)", width=1),
                                 showlegend=False, hoverinfo="skip", xaxis="x2", yaxis="y2",
                                 uid=f"PCA_LEVEL_{label}"))
    fig.add_trace(swept(0))
    fig.add_trace(current(0))
    swept_index = len(fig.data) - 2
    animated = [1, 2, 3, swept_index, swept_index + 1]

    frames_list = []
    for t in range(len(angles)):
        segments, points = projections(angles[t])
        frames_list.append(
            go.Frame(
                name=str(t),
                data=[segments, points, axis_trace(angles[t]), swept(t), current(t)],
                traces=animated,
                layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)),
            )
        )
    fig.frames = frames_list
    sign_free = abs(float(first @ fitted_first)) / max(float(np.linalg.norm(fitted_first)), 1e-12)
    matches = bool(
        sign_free > 1 - 1e-8 and np.isclose(values[0], float(estimator.explained_variance_[0]), rtol=1e-8)
    )
    finish_layout(
        fig,
        title=title,
        subtitle=(
            "The first principal component is the direction of largest projected variance · "
            "the sweep turns from PC2 to PC1"
        ),
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(angles))],
        slider_labels=[f"{degrees(phi):.0f}°" for phi in angles],
        slider_prefix="Angle φ: ",
        frame_duration=frame_duration,
        feature_names=feature_names,
        left_ranges=box,
        right_axes={
            "x": dict(title="angle φ of w (degrees)", range=[start_degrees, start_degrees + 180], dtick=30),
            "y": dict(title="variance of the projections", range=[0, 1.12 * values[0]]),
        },
        theme=theme,
    )
    record(
        fig,
        PCA_META_KEY,
        {
            "lesson": "direction of largest projected variance",
            "eigenvalues": values.tolist(),
            "first_direction": first.tolist(),
            "first_angle_degrees": degrees(angles[-1]),
            "angles_degrees": [degrees(phi) for phi in angles],
            "variance_ddof": 1,
            "matches_estimator": matches,
            "estimator_explained_variance": [float(v) for v in estimator.explained_variance_],
        },
    )
    return fig


__all__ = ["PCA_META_KEY", "build_pca_figure", "principal_axes"]
