r"""Bias and variance as model complexity grows.

A polynomial of degree :math:`p` is fitted to a training split for every
:math:`p`; the left panel draws the fitted curve over the training and
validation points, the right panel the two mean squared errors against the
degree.  Low degrees miss the shape (both errors high: bias); high degrees
chase the training noise (training error keeps falling while validation error
rises: variance).  The degree with the lowest validation error is marked.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import annotation_rows, finish_layout, fmt, record
from ..theme import data_marker_style, model_line_style

BIAS_VARIANCE_META_KEY = "mlektic_bias_variance"


def polynomial_model(degree: int, estimator: Any = None):
    """Polynomial features, standardised, then the estimator (least squares by default)."""
    from sklearn.base import clone
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    final = LinearRegression() if estimator is None else clone(estimator)
    return make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), final)


def build_bias_variance_figure(
    x: np.ndarray,
    y: np.ndarray,
    *,
    degrees: list[int],
    estimator: Any = None,
    validation_size: float = 0.3,
    random_state: int | None = 0,
    feature_name: str = "x",
    title: str,
    dec: int = 3,
    frame_duration: int = 500,
    theme: str | None = None,
) -> go.Figure:
    """Fitted curve per degree (left) and training/validation MSE per degree (right)."""
    from sklearn.model_selection import train_test_split

    x_train, x_val, y_train, y_val = train_test_split(
        x.reshape(-1, 1), y, test_size=validation_size, random_state=random_state
    )
    grid = np.linspace(x.min(), x.max(), 300).reshape(-1, 1)
    curves, train_error, val_error = [], [], []
    for degree in degrees:
        model = polynomial_model(degree, estimator).fit(x_train, y_train)
        curves.append(model.predict(grid))
        train_error.append(float(np.mean((model.predict(x_train) - y_train) ** 2)))
        val_error.append(float(np.mean((model.predict(x_val) - y_val) ** 2)))
    best = int(np.argmin(val_error))
    span_y = float(np.ptp(y)) or 1.0
    y_range = [float(y.min()) - 0.25 * span_y, float(y.max()) + 0.25 * span_y]
    x_pad = 0.03 * (float(np.ptp(x)) or 1.0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_train[:, 0], y=y_train, mode="markers", name="Data", marker=data_marker_style(theme=theme),
                             hovertemplate="train (%{x:.3f}, %{y:.3f})<extra></extra>"))
    fig.add_trace(go.Scatter(x=x_val[:, 0], y=y_val, mode="markers", name="Validation",
                             marker=dict(size=8, symbol="circle-open", color="#ffd166", line=dict(width=2)),
                             hovertemplate="validation (%{x:.3f}, %{y:.3f})<extra></extra>", uid="BV_VALIDATION"))

    def curve(t: int) -> go.Scatter:
        return go.Scatter(x=grid[:, 0], y=np.clip(curves[t], *y_range), mode="lines", name="Model",
                          line=model_line_style(theme=theme), uid="MODEL_LINE")

    fig.add_trace(curve(0))
    for values, name, dash, uid in ((train_error, "Training error", "dot", "BV_TRAIN_FULL"),
                                    (val_error, "Validation error", "dot", "BV_VAL_FULL")):
        fig.add_trace(go.Scatter(x=degrees, y=values, mode="lines", line=dict(color="rgba(160,160,160,0.55)", dash=dash),
                                 showlegend=False, xaxis="x2", yaxis="y2", hoverinfo="skip", uid=uid))
    fig.add_trace(go.Scatter(x=[degrees[best]], y=[val_error[best]], mode="markers", name="Best degree",
                             marker=dict(symbol="star", size=16, color="#ffd166", line=dict(color="#111", width=1)),
                             xaxis="x2", yaxis="y2", hovertemplate="degree %{x}<br>MSE=%{y:.4f}<extra></extra>",
                             uid="BV_BEST"))

    def errors(t: int) -> list[go.Scatter]:
        return [
            go.Scatter(x=degrees[: t + 1], y=train_error[: t + 1], mode="lines+markers", name="Training error",
                       line=dict(color="#00cc96", width=2.5), marker=dict(size=7), xaxis="x2", yaxis="y2",
                       hovertemplate="degree %{x}<br>train MSE=%{y:.4f}<extra></extra>", uid="BV_TRAIN"),
            go.Scatter(x=degrees[: t + 1], y=val_error[: t + 1], mode="lines+markers", name="Validation error",
                       line=dict(color="#ef553b", width=2.5), marker=dict(size=7), xaxis="x2", yaxis="y2",
                       hovertemplate="degree %{x}<br>validation MSE=%{y:.4f}<extra></extra>", uid="BV_VAL"),
        ]

    for trace in errors(0):
        fig.add_trace(trace)
    animated = [2, len(fig.data) - 2, len(fig.data) - 1]

    equations = [
        r"$\hat y=\theta_0+\sum_{j=1}^{p}\theta_j x^j,\qquad "
        r"\text{MSE}=\frac{1}{m}\sum_{i=1}^{m}\left(y_i-\hat y_i\right)^2$",
        r"$\text{small } p:\ \text{both errors high (bias)}\qquad "
        r"\text{large } p:\ \text{training error falls, validation error rises (variance)}$",
    ]

    def state(t: int) -> str:
        return (
            rf"$p={degrees[t]}:\quad \text{{training MSE}}={fmt(train_error[t], dec)},\quad "
            rf"\text{{validation MSE}}={fmt(val_error[t], dec)}$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=[curve(t), *errors(t)], traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(len(degrees))
    ]
    every = train_error + val_error
    low, high = min(every), max(every)
    finish_layout(
        fig,
        title=title,
        subtitle=(
            f"Polynomial least squares on a {int(round((1 - validation_size) * 100))}% training split · "
            f"lowest validation error at degree {degrees[best]}"
        ),
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(degrees))],
        slider_labels=[str(degree) for degree in degrees],
        slider_prefix="Degree p = ",
        frame_duration=frame_duration,
        feature_names=[feature_name, "y"],
        left_ranges=([float(x.min()) - x_pad, float(x.max()) + x_pad], y_range),
        right_axes={
            "x": dict(title="polynomial degree p", dtick=1),
            "y": dict(title="mean squared error", type="log", range=[np.log10(low) - 0.15, np.log10(high) + 0.15]),
        },
        equal_scale=False,
        theme=theme,
    )
    record(
        fig,
        BIAS_VARIANCE_META_KEY,
        {
            "degrees": list(degrees),
            "training_mse": train_error,
            "validation_mse": val_error,
            "best_degree": degrees[best],
            "validation_size": validation_size,
            "train_rows": int(len(y_train)),
            "validation_rows": int(len(y_val)),
        },
    )
    return fig


__all__ = ["BIAS_VARIANCE_META_KEY", "build_bias_variance_figure", "polynomial_model"]
