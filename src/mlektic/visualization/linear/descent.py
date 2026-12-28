r"""Simulated gradient descent on a fitted one-input linear model's objective.

Closed-form estimators (``LinearRegression``, ``Ridge``) never iterate, so
their default animation is a labelled interpolation.  This lesson runs real
gradient descent on the *same* objective the estimator minimised,

.. math::

    J(\theta)=\frac1n\sum_{i=1}^n\bigl(y_i-\theta_0-\theta_1x_i\bigr)^2
    +\frac{\alpha}{n}\theta_1^2,

(``α = 0`` for ``LinearRegression``; scikit-learn's ``Ridge`` minimises ``n``
times this, which has the same minimiser and the same descent directions) and
shows it twice: the line moving through the data, and the path of
``θ = (θ₀, θ₁)`` over the level curves of ``J``.  The run is labelled as a
simulation: it is not the estimator's own fit, but it ends where the estimator
ended, the exact minimiser ``θ*`` from the normal equations, which is also
drawn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..theme import (
    create_annotation,
    data_marker_style,
    get_base_layout,
    get_legend_props,
    get_sliders,
    get_updatemenus,
    model_line_style,
)

DESCENT_META_KEY = "mlektic_descent"
CONTOUR_GRID = 81
CONTOUR_LEVELS = 14
# A run whose objective grows past this multiple of its start has diverged.
DIVERGENCE_FACTOR = 1.0e8
# Plot spans that differ by more than this factor are drawn on separate scales.
ISOTROPIC_RATIO = 4.0


@dataclass
class DescentRun:
    """Every state of one simulated run, in the coordinates it ran in."""

    theta: np.ndarray  # (T, 2): θ₀, θ₁ after each update; row 0 is the start
    loss: np.ndarray  # (T,): J over every sample
    gradient_norm: np.ndarray  # (T,): ‖∇J‖ over every sample at each state
    optimum: np.ndarray  # (2,)
    optimum_loss: float
    learning_rate: float
    lipschitz: float
    batch_size: int
    diverged: bool
    x: np.ndarray  # the input the run used (scaled when requested)
    scale: tuple[float, float] = field(default=(0.0, 1.0))  # (mean, std) when scaled


def _objective(theta0, theta1, x, y, alpha):
    residual = y[None, :] - theta0[:, None] - theta1[:, None] * x[None, :]
    return np.mean(residual**2, axis=1) + alpha / x.size * theta1**2


def _full_gradient(theta, x, y, alpha):
    residual = y - theta[0] - theta[1] * x
    n = x.size
    return np.array(
        [
            -2.0 * residual.mean(),
            -2.0 * np.mean(residual * x) + 2.0 * alpha / n * theta[1],
        ]
    )


def normal_equations(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """The exact minimiser of ``J`` (intercept not penalised)."""
    n = x.size
    matrix = np.array([[n, x.sum()], [x.sum(), np.dot(x, x) + alpha]], dtype=float)
    vector = np.array([y.sum(), np.dot(x, y)], dtype=float)
    if alpha == 0 and np.ptp(x) == 0:
        return np.array([y.mean(), 0.0])
    return np.linalg.solve(matrix, vector)


def hessian(x: np.ndarray, alpha: float) -> np.ndarray:
    """The (constant) Hessian of ``J``."""
    n = x.size
    return 2.0 / n * np.array([[n, x.sum()], [x.sum(), np.dot(x, x) + alpha]], dtype=float)


def simulate_descent(
    x: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float = 0.0,
    learning_rate: float | None = None,
    steps: int = 100,
    batch_size: int | None = None,
    start: tuple[float, float] = (0.0, 0.0),
    random_state: int | None = 0,
    scale_features: bool = False,
) -> DescentRun:
    """Run (mini-batch) gradient descent on ``J`` and record every state."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    scale = (0.0, 1.0)
    if scale_features:
        std = float(x.std())
        if std <= 0:
            raise ValueError("scale_features needs an input that is not constant.")
        scale = (float(x.mean()), std)
        x = (x - scale[0]) / scale[1]
        # The slope in standardized coordinates is std times the raw slope.
        alpha = alpha / std**2
    n = x.size
    lipschitz = float(np.linalg.eigvalsh(hessian(x, alpha)).max())
    eta = 1.0 / lipschitz if learning_rate is None else float(learning_rate)
    batch = n if batch_size is None else int(batch_size)
    rng = np.random.default_rng(random_state)

    theta = np.array(start, dtype=float)
    states = [theta.copy()]
    order = rng.permutation(n)
    cursor = 0
    start_loss = float(_objective(theta[:1], theta[1:], x, y, alpha)[0])
    diverged = False
    for _ in range(steps):
        if batch >= n:
            gradient = _full_gradient(theta, x, y, alpha)
        else:
            if cursor + batch > n:
                order = rng.permutation(n)
                cursor = 0
            index = order[cursor : cursor + batch]
            cursor += batch
            residual = y[index] - theta[0] - theta[1] * x[index]
            gradient = np.array(
                [
                    -2.0 * residual.mean(),
                    -2.0 * np.mean(residual * x[index]) + 2.0 * alpha / n * theta[1],
                ]
            )
        theta = theta - eta * gradient
        loss = float(_objective(theta[:1], theta[1:], x, y, alpha)[0])
        if not np.all(np.isfinite(theta)) or not np.isfinite(loss) or loss > DIVERGENCE_FACTOR * max(start_loss, 1e-12):
            diverged = True
            break
        states.append(theta.copy())

    path = np.asarray(states)
    loss = _objective(path[:, 0], path[:, 1], x, y, alpha)
    # Above 2/L full-batch descent grows along the steepest direction; once J has
    # grown past its start the run is diverging even if it has not yet blown up.
    if batch >= n and eta * lipschitz > 2.0 and loss[-1] > loss[0]:
        diverged = True
    gradient_norm = np.array([np.linalg.norm(_full_gradient(state, x, y, alpha)) for state in path])
    optimum = normal_equations(x, y, alpha)
    optimum_loss = float(_objective(optimum[:1], optimum[1:], x, y, alpha)[0])
    return DescentRun(
        theta=path,
        loss=loss,
        gradient_norm=gradient_norm,
        optimum=optimum,
        optimum_loss=optimum_loss,
        learning_rate=eta,
        lipschitz=lipschitz,
        batch_size=batch,
        diverged=diverged,
        x=x,
        scale=scale,
    )


def _displayed_states(count: int, max_frames: int | None) -> np.ndarray:
    if max_frames is None or count <= max_frames:
        return np.arange(count)
    return np.unique(np.round(np.linspace(0, count - 1, max_frames)).astype(int))


def _fmt(value: float, dec: int) -> str:
    text = f"{value:.{dec}f}"
    return "0." + "0" * dec if text in {"-0." + "0" * dec, "-0"} else text


def _span(values: np.ndarray, pad: float = 0.15) -> list[float]:
    lo, hi = float(np.min(values)), float(np.max(values))
    width = hi - lo
    if width <= 1e-12:
        width = max(abs(hi), 1.0)
    return [lo - pad * width, hi + pad * width]


def build_descent_figure(
    run: DescentRun,
    x_original: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float,
    estimator_name: str,
    title: str,
    dec: int = 4,
    frame_duration: int = 80,
    max_frames: int | None = 60,
    theme: str | None = None,
    feature_name: str | None = None,
    input_affine: tuple[float, float] | None = None,
) -> go.Figure:
    """The two-panel lesson: the line in the data, and θ over the level curves of J."""
    x_original = np.asarray(x_original, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    shown = _displayed_states(len(run.theta), max_frames)
    mean, std = run.scale
    scaled = run.scale != (0.0, 1.0)
    pre_scale, pre_shift = input_affine if input_affine is not None else (1.0, 0.0)
    preprocessed = input_affine is not None

    # Contour of J over a box holding the whole path and the minimiser.
    points = np.vstack([run.theta, run.optimum[None, :]])
    range0, range1 = _span(points[:, 0]), _span(points[:, 1])
    span0, span1 = range0[1] - range0[0], range1[1] - range1[0]
    isotropic = max(span0, span1) / max(min(span0, span1), 1e-12) <= ISOTROPIC_RATIO
    if isotropic:
        # Equal units on both axes: the path then crosses level curves at right angles.
        half = max(span0, span1) / 2.0
        centre0, centre1 = sum(range0) / 2.0, sum(range1) / 2.0
        range0, range1 = [centre0 - half, centre0 + half], [centre1 - half, centre1 + half]
    grid0 = np.linspace(*range0, CONTOUR_GRID)
    grid1 = np.linspace(*range1, CONTOUR_GRID)
    g0, g1 = np.meshgrid(grid0, grid1)
    effective_alpha = alpha / std**2
    loss_grid = _objective(g0.ravel(), g1.ravel(), run.x, y, effective_alpha).reshape(g0.shape)
    excess = np.sqrt(np.maximum(loss_grid - run.optimum_loss, 0.0))

    # The data panel draws the line in the original input units.
    x_line = np.linspace(*_span(x_original, 0.05), 60)
    x_model_line = x_line * pre_scale + pre_shift
    z_line = (x_model_line - mean) / std

    def line(theta: np.ndarray) -> np.ndarray:
        return theta[0] + theta[1] * z_line

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=x_original, y=y, mode="markers", name="Data", marker=data_marker_style(theme=theme),
                   xaxis="x", yaxis="y")
    )
    fig.add_trace(
        go.Scatter(x=x_line, y=line(run.optimum), mode="lines", name="Least-squares fit θ*",
                   line=dict(color="rgba(200,200,200,0.75)", width=2, dash="dash"), hoverinfo="skip",
                   xaxis="x", yaxis="y", uid="DESCENT_OPTIMUM_LINE")
    )
    fig.add_trace(
        go.Scatter(x=x_line, y=line(run.theta[0]), mode="lines", name="Model", line=model_line_style(theme=theme),
                   xaxis="x", yaxis="y", uid="MODEL_LINE")
    )
    fig.add_trace(
        go.Contour(
            x=grid0, y=grid1, z=excess, customdata=loss_grid,
            colorscale="Blues", reversescale=True, ncontours=CONTOUR_LEVELS,
            contours=dict(coloring="heatmap", showlines=True), line=dict(width=0.6, color="rgba(255,255,255,0.35)"),
            showscale=True, opacity=0.9, name="J(θ)",
            colorbar=dict(title=dict(text="√(J − J*)", side="right"), len=0.62, y=0.0, yanchor="bottom", x=0.955,
                          thickness=12),
            hovertemplate="θ₀=%{x:.3f}<br>θ₁=%{y:.3f}<br>J=%{customdata:.4f}<extra></extra>",
            xaxis="x2", yaxis="y2", uid="DESCENT_CONTOUR",
        )
    )
    fig.add_trace(
        go.Scatter(x=[run.optimum[0]], y=[run.optimum[1]], mode="markers", name="Minimum θ*",
                   marker=dict(symbol="star", size=16, color="#ffd166", line=dict(color="#111111", width=1)),
                   hovertemplate="θ*=(%{x:.4f}, %{y:.4f})<extra></extra>", xaxis="x2", yaxis="y2",
                   uid="DESCENT_OPTIMUM")
    )

    path_x = run.theta[:, 0].tolist()
    path_y = run.theta[:, 1].tolist()

    def path_trace(t: int) -> go.Scatter:
        upto = int(t)
        return go.Scatter(
            x=[value if i <= upto else None for i, value in enumerate(path_x)],
            y=[value if i <= upto else None for i, value in enumerate(path_y)],
            mode="lines", name="Descent path",
            line=dict(color="#ef553b", width=2),
            hoverinfo="skip", xaxis="x2", yaxis="y2", uid="DESCENT_PATH",
        )

    def point_trace(t: int) -> go.Scatter:
        return go.Scatter(
            x=[run.theta[t, 0]], y=[run.theta[t, 1]], mode="markers", name="θ⁽ᵗ⁾", showlegend=False,
            marker=dict(size=12, color="#ef553b", line=dict(color="#ffffff", width=2)),
            hovertemplate="θ=(%{x:.4f}, %{y:.4f})<extra></extra>", xaxis="x2", yaxis="y2", uid="DESCENT_POINT",
        )

    fig.add_trace(path_trace(0))
    fig.add_trace(point_trace(0))

    penalty = r" + \frac{\alpha}{n}\theta_1^2" if alpha > 0 else ""
    if scaled and alpha > 0:
        penalty = r" + \frac{\alpha}{n s^2}\theta_1^2"
    feature = r"z_i" if (scaled or preprocessed) else r"x_i"
    objective_tex = rf"$J(\theta)=\frac{{1}}{{n}}\sum_{{i=1}}^{{n}}\left(y_i-\theta_0-\theta_1{feature}\right)^2{penalty}$"
    full_batch = run.batch_size >= len(y)
    batch_text = r"\nabla J" if full_batch else r"\nabla J_{\mathcal{B}}"
    batch_size_text = "" if full_batch else rf",\quad |\mathcal{{B}}|={run.batch_size}"
    update_tex = (
        rf"$\theta^{{(t+1)}}=\theta^{{(t)}}-\eta\,{batch_text}(\theta^{{(t)}}),\quad "
        rf"\eta={_fmt(run.learning_rate, max(dec, 4))}=\frac{{{_fmt(run.learning_rate * run.lipschitz, 2)}}}{{L}}"
        rf"{batch_size_text}$"
    )

    def state_tex(t: int) -> str:
        theta = run.theta[t]
        return (
            rf"$t={t}:\quad\theta=\left({_fmt(theta[0], dec)},\ {_fmt(theta[1], dec)}\right),\quad "
            rf"J={_fmt(run.loss[t], dec)},\quad \lVert\nabla J\rVert={_fmt(run.gradient_norm[t], dec)}$"
        )

    def annotations(t: int) -> list[dict]:
        return [
            create_annotation(objective_tex, y=1.27, theme=theme),
            create_annotation(update_tex, y=1.17, theme=theme),
            create_annotation(state_tex(t), y=1.07, theme=theme),
        ]

    frames = []
    for t in shown:
        frames.append(
            go.Frame(
                name=str(int(t)),
                data=[
                    go.Scatter(x=x_line, y=line(run.theta[t]), mode="lines", uid="MODEL_LINE"),
                    path_trace(int(t)),
                    point_trace(int(t)),
                ],
                traces=[2, 5, 6],
                layout=go.Layout(annotations=annotations(int(t))),
            )
        )
    fig.frames = frames

    sliders = get_sliders(len(shown), theme=theme)
    for step, t in zip(sliders[0]["steps"], shown):
        step["args"][0] = [str(int(t))]
        step["label"] = str(int(t))
    sliders[0]["currentvalue"]["prefix"] = "Iteration: "

    subtitle = (
        f"Simulated gradient descent on {estimator_name}'s objective · not the estimator's own fit · "
        f"{len(run.theta) - 1} updates" + (" · diverged" if run.diverged else "")
    )
    layout = get_base_layout(f"{title}<br><span style='font-size:12px'>{subtitle}</span>", margin_t=190,
                             theme=theme)
    data_range_x = _span(x_original, 0.05)
    all_lines = np.concatenate([line(run.theta[t]) for t in shown] + [y])
    data_range_y = _span(np.clip(all_lines, *_span(y, 1.0)), 0.05)
    x_label = feature_name if feature_name else "x"
    xaxis_title = x_label if not (scaled or preprocessed) else f"{x_label} (original units)"
    fig.update_layout(
        **layout,
        annotations=annotations(0),
        sliders=sliders,
        updatemenus=get_updatemenus(frame_duration, theme=theme),
        legend=get_legend_props(x=0.44, y=0.02, theme=theme),
        xaxis=dict(domain=[0.0, 0.44], title=xaxis_title, range=data_range_x),
        yaxis=dict(domain=[0.0, 0.86], title="y", range=data_range_y),
        xaxis2=dict(domain=[0.55, 0.94], title="θ₀", range=range0, anchor="y2"),
        yaxis2=dict(domain=[0.0, 0.86], title="θ₁", range=range1, anchor="x2",
                    **({"scaleanchor": "x2", "scaleratio": 1} if isotropic else {})),
    )
    if scaled:
        fig.add_annotation(
            text=f"z = (x − {_fmt(mean, 2)}) / s, s = {_fmt(std, 2)}", xref="x2 domain", yref="y2 domain", x=0.02, y=0.98,
            xanchor="left", yanchor="top", showarrow=False, font=dict(size=12),
        )

    distance = float(np.linalg.norm(run.theta[-1] - run.optimum))
    meta = dict(fig.layout.meta or {}) if isinstance(fig.layout.meta, dict) else {}
    meta[DESCENT_META_KEY] = {
        "simulated": True,
        "estimator": estimator_name,
        "objective": "mean squared error" + (
            (" + (alpha/(n s²))·theta_1²" if scaled else " + (alpha/n)·theta_1²") if alpha > 0 else ""
        ),
        "alpha": float(alpha),
        "effective_alpha": float(effective_alpha),
        "learning_rate": float(run.learning_rate),
        "lipschitz_constant": float(run.lipschitz),
        "batch_size": int(run.batch_size),
        "updates": int(len(run.theta) - 1),
        "displayed_iterations": [int(t) for t in shown],
        "start": [float(v) for v in run.theta[0]],
        "final": [float(v) for v in run.theta[-1]],
        "optimum": [float(v) for v in run.optimum],
        "final_distance_to_optimum": distance,
        "diverged": bool(run.diverged),
        "feature_scaling": {"mean": float(mean), "std": float(std)} if scaled else None,
        "equal_axis_scale": bool(isotropic),
        "contour": "sqrt(J - J*) so equally spaced levels are equally spaced ellipses",
    }
    fig.update_layout(meta=meta)
    return fig


def descent_objective(estimator: Any) -> tuple[float, str]:
    """The ridge strength ``α`` and name of a supported fitted estimator."""
    name = type(estimator).__name__
    if not getattr(estimator, "fit_intercept", True):
        raise ValueError("visualize_lr_descent needs an estimator fitted with fit_intercept=True.")
    if name == "LinearRegression":
        return 0.0, name
    if name == "Ridge":
        alpha = np.asarray(estimator.alpha, dtype=float)
        if alpha.size != 1:
            raise ValueError("visualize_lr_descent supports a single Ridge alpha.")
        return float(alpha), name
    if name == "RidgeCV" and hasattr(estimator, "alpha_"):
        return float(np.asarray(estimator.alpha_, dtype=float).ravel()[0]), name
    raise TypeError(
        "visualize_lr_descent replays the squared-error objective of LinearRegression, Ridge, or RidgeCV; "
        f"{name} minimises a different objective."
    )


__all__ = [
    "DESCENT_META_KEY",
    "DescentRun",
    "build_descent_figure",
    "descent_objective",
    "hessian",
    "normal_equations",
    "simulate_descent",
]
