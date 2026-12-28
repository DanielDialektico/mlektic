r"""Regularization paths for Ridge, Lasso, and ElasticNet.

A penalised fit is also a constrained one: the solution :math:`\theta(\alpha)`
minimises the squared error over the region where the penalty is at most its
own value, so the error contour through :math:`\theta(\alpha)` just touches
that region: a circle for Ridge, a diamond for Lasso (whose corners give exact
zeros), a rounded diamond for ElasticNet.  The lesson lowers :math:`\alpha`
from a strong penalty to the estimator's own, drawing the region, the touching
contour, and every coefficient's path.  With two inputs the left panel is the
:math:`(\theta_1,\theta_2)` plane; with any other number it is a bar per
coefficient.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import annotation_rows, color, ellipse, finish_layout, fmt, record

REGULARIZATION_META_KEY = "mlektic_regularization"
CONTOUR_LEVELS = 7


@dataclass
class Penalty:
    """The penalty of one estimator family, in scikit-learn's own scale."""

    name: str
    alpha: float
    l1_ratio: float  # 0 for Ridge, 1 for Lasso
    error_scale: float  # the error term is error_scale · ‖y − Xθ‖²

    def value(self, theta: np.ndarray) -> float:
        """``ρ‖θ‖₁ + (1 − ρ)/2·‖θ‖²`` (ElasticNet, Lasso) or ``‖θ‖²`` (Ridge), without α."""
        if self.name == "Ridge":
            return float(theta @ theta)
        return float(self.l1_ratio * np.abs(theta).sum() + (1 - self.l1_ratio) / 2 * theta @ theta)

    def boundary(self, level: float, points: int = 181) -> np.ndarray:
        """The 2D region where the penalty equals ``level``."""
        angle = np.linspace(0.0, 2.0 * np.pi, points)
        u = np.column_stack([np.cos(angle), np.sin(angle)])
        if self.name == "Ridge":
            return u * np.sqrt(max(level, 0.0))
        a = (1 - self.l1_ratio) / 2
        b = self.l1_ratio * np.abs(u).sum(axis=1)
        if a < 1e-12:
            radius = level / b
        else:
            radius = (-b + np.sqrt(b * b + 4 * a * level)) / (2 * a)
        return u * radius[:, None]


def penalty_of(estimator: Any, n: int) -> Penalty:
    """The penalty of a fitted Ridge, RidgeCV, Lasso, LassoCV, ElasticNet, or ElasticNetCV."""
    kind = type(estimator).__name__
    if kind == "Ridge":
        alpha = np.asarray(estimator.alpha, dtype=float)
        if alpha.size != 1:
            raise ValueError("visualize_regularization supports a single Ridge alpha.")
        return Penalty("Ridge", float(alpha), 0.0, 1.0)
    if kind == "RidgeCV":
        alpha = np.asarray(estimator.alpha_, dtype=float)
        if alpha.size != 1:
            raise ValueError("visualize_regularization supports a single RidgeCV alpha.")
        return Penalty("Ridge", float(alpha.item()), 0.0, 1.0)
    if kind == "Lasso":
        return Penalty("Lasso", float(estimator.alpha), 1.0, 1.0 / (2 * n))
    if kind == "LassoCV":
        return Penalty("Lasso", float(estimator.alpha_), 1.0, 1.0 / (2 * n))
    if kind == "ElasticNet":
        return Penalty("ElasticNet", float(estimator.alpha), float(estimator.l1_ratio), 1.0 / (2 * n))
    if kind == "ElasticNetCV":
        return Penalty("ElasticNet", float(estimator.alpha_), float(estimator.l1_ratio_), 1.0 / (2 * n))
    raise TypeError(
        "visualize_regularization expects a fitted Ridge, RidgeCV, Lasso, LassoCV, "
        f"ElasticNet, or ElasticNetCV; got {kind}."
    )


def _regression_data(estimator, X, y):
    """Profile out the intercept only when it is a free parameter."""
    if estimator.fit_intercept:
        return X - X.mean(axis=0), y - y.mean()
    return X, y


def alpha_grid(estimator: Any, penalty: Penalty, X: np.ndarray, y: np.ndarray, frames: int) -> np.ndarray:
    """From a penalty strong enough to (nearly) zero every coefficient down to the estimator's."""
    Xc, yc = _regression_data(estimator, X, y)
    if penalty.name == "Ridge":
        # α well above the largest eigenvalue of XᵀX shrinks every coefficient below 1% of OLS.
        start = 100.0 * float(np.linalg.eigvalsh(Xc.T @ Xc).max())
    else:
        start = 1.05 * float(np.max(np.abs(Xc.T @ yc))) / (len(y) * max(penalty.l1_ratio, 1e-3))
    start = max(start, 10.0 * penalty.alpha)
    if penalty.alpha == 0:
        # Linear coordinates include the exact unpenalized endpoint.
        return np.linspace(start or 1.0, 0.0, frames) if frames > 1 else np.zeros(1)
    return np.geomspace(start, penalty.alpha, frames)


def _fixed_alpha_model(estimator: Any, alpha: float) -> Any:
    """Build an unfitted fixed-alpha regressor matching ``estimator`` (including *CV variants)."""
    from sklearn.base import clone
    from sklearn.linear_model import ElasticNet, Lasso, Ridge

    kind = type(estimator).__name__
    if kind == "RidgeCV":
        return Ridge(
            alpha=float(alpha),
            fit_intercept=bool(getattr(estimator, "fit_intercept", True)),
        )
    if kind == "LassoCV":
        return Lasso(
            alpha=float(alpha),
            fit_intercept=bool(getattr(estimator, "fit_intercept", True)),
            positive=bool(getattr(estimator, "positive", False)),
            max_iter=int(getattr(estimator, "max_iter", 1000)),
            tol=float(getattr(estimator, "tol", 1e-4)),
        )
    if kind == "ElasticNetCV":
        return ElasticNet(
            alpha=float(alpha),
            l1_ratio=float(estimator.l1_ratio_),
            fit_intercept=bool(getattr(estimator, "fit_intercept", True)),
            positive=bool(getattr(estimator, "positive", False)),
            max_iter=int(getattr(estimator, "max_iter", 1000)),
            tol=float(getattr(estimator, "tol", 1e-4)),
        )
    return clone(estimator).set_params(alpha=float(alpha))


def coefficient_path(estimator: Any, X: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """The coefficients of a clone of the estimator at every α."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    fitted_alpha = float(
        np.asarray(estimator.alpha_ if hasattr(estimator, "alpha_") else estimator.alpha, dtype=float).item()
    )
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for alpha in alphas:
            if alpha == fitted_alpha or (alpha == 0 and fitted_alpha == 0):
                # Preserve the fitted solution at the estimator's own α.
                rows.append(np.ravel(estimator.coef_).astype(float))
                continue
            model = _fixed_alpha_model(estimator, float(alpha))
            rows.append(np.ravel(model.fit(X, y).coef_).astype(float))
    return np.asarray(rows)


def build_regularization_figure(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: list[str],
    frames: int = 40,
    title: str,
    dec: int = 3,
    frame_duration: int = 150,
    theme: str | None = None,
) -> go.Figure:
    """Constraint geometry (two inputs) or coefficient bars, next to the coefficient paths."""
    n, d = X.shape
    penalty = penalty_of(estimator, n)
    alphas = alpha_grid(estimator, penalty, X, y, frames)
    # The faint full path continues past the estimator's α towards least squares.
    path = coefficient_path(estimator, X, y, alphas)
    full, full_alphas = path, alphas
    if penalty.alpha > 0:
        tail = np.geomspace(penalty.alpha, penalty.alpha * 1e-4, 15)[1:]
        full = np.vstack([path, coefficient_path(estimator, X, y, tail)])
        full_alphas = np.concatenate([alphas, tail])
    Xc, yc = _regression_data(estimator, X, y)
    ols = np.linalg.lstsq(Xc, yc, rcond=None)[0]
    gram = Xc.T @ Xc

    def rss(theta: np.ndarray) -> float:
        residual = yc - Xc @ theta
        return float(residual @ residual)

    zero_tol = 1e-10 * max(1.0, float(np.abs(full).max()))
    geometry = d == 2
    fig = go.Figure()

    if geometry:
        span = np.abs(np.vstack([full, ols[None, :], np.zeros((1, 2))])).max(axis=0)
        reach = 1.15 * float(max(span.max(), 1e-9))
        box = ([-reach, reach], [-reach, reach])
        rss_min = rss(ols)
        levels = np.quantile([rss(theta) - rss_min for theta in path], np.linspace(0.05, 0.95, CONTOUR_LEVELS))
        rank = np.linalg.matrix_rank(gram)
        if rank == 2:
            inverse = np.linalg.inv(gram)
        elif rank == 1:
            eigenvalues, vectors = np.linalg.eigh(gram)
            normal = vectors[:, -1]
            tangent = vectors[:, 0]

        def contour(level):
            level = max(level, 0.0)
            if rank == 2:
                return ellipse(ols, inverse, np.sqrt(level))
            if rank == 0:
                return np.empty((0, 2))  # Every point has the same RSS.
            # Each level is a pair of parallel lines. Clip to the coefficient box.
            segments = []
            for offset in np.unique(np.array([-1, 1]) * np.sqrt(level / eigenvalues[-1])):
                point = normal * (ols @ normal + offset)
                lo, hi = -np.inf, np.inf
                for origin, direction in zip(point, tangent):
                    if direction == 0:
                        if abs(origin) > reach:
                            lo, hi = 1, 0
                        continue
                    a, b = sorted(((-reach - origin) / direction, (reach - origin) / direction))
                    lo, hi = max(lo, a), min(hi, b)
                if lo <= hi:
                    segments.extend([point + lo * tangent, point + hi * tangent, [np.nan, np.nan]])
            return np.asarray(segments).reshape(-1, 2)


        xs: list = []
        ys: list = []
        for level in levels:
            ring = contour(level)
            xs += ring[:, 0].tolist() + [None]
            ys += ring[:, 1].tolist() + [None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(150,150,150,0.45)", width=1),
                                 name="RSS contours", hoverinfo="skip", uid="REG_CONTOURS"))
        fig.add_trace(go.Scatter(x=[ols[0]], y=[ols[1]], mode="markers", name="Least squares θ̂",
                                 marker=dict(symbol="star", size=15, color="#ffd166", line=dict(color="#111", width=1)),
                                 hovertemplate="θ̂=(%{x:.3f}, %{y:.3f})<extra></extra>", uid="REG_OLS"))
        fig.add_trace(go.Scatter(x=full[:, 0], y=full[:, 1], mode="lines", name="θ(α) for every α",
                                 line=dict(color="rgba(160,160,160,0.7)", width=1.5, dash="dot"), hoverinfo="skip",
                                 uid="REG_FULL_PATH"))

        def frame_left(t: int) -> list[go.Scatter]:
            theta = path[t]
            region = penalty.boundary(penalty.value(theta))
            touching = contour(rss(theta) - rss_min)
            return [
                go.Scatter(x=region[:, 0], y=region[:, 1], mode="lines", fill="toself",
                           fillcolor="rgba(99,110,250,0.18)", line=dict(color="#636efa", width=2),
                           name="Penalty region", hoverinfo="skip", uid="REG_REGION"),
                go.Scatter(x=touching[:, 0], y=touching[:, 1], mode="lines", line=dict(color="#ef553b", width=2),
                           name="Touching RSS contour", hoverinfo="skip", uid="REG_TOUCHING"),
                go.Scatter(x=[theta[0]], y=[theta[1]], mode="markers", name="θ(α)",
                           marker=dict(size=12, color="#ef553b", line=dict(color="#ffffff", width=2)),
                           hovertemplate="θ=(%{x:.4f}, %{y:.4f})<extra></extra>", uid="MODEL_POINT"),
            ]

        left_names = [f"θ₁ ({feature_names[0]})", f"θ₂ ({feature_names[1]})"]
        left_ranges = box
    else:
        reach = 1.15 * float(max(np.abs(full).max(), np.abs(ols).max(), 1e-9))
        fig.add_trace(go.Scatter(x=list(range(d)), y=ols, mode="markers", name="Least squares θ̂",
                                 marker=dict(symbol="line-ew-open", size=26, color="#ffd166", line=dict(width=3)),
                                 hovertemplate="θ̂=%{y:.4f}<extra></extra>", uid="REG_OLS"))

        def frame_left(t: int) -> list[go.Bar]:
            return [go.Bar(x=list(range(d)), y=path[t], marker=dict(color=[color(j) for j in range(d)]),
                           name="θⱼ(α)", hovertemplate="θ=%{y:.4f}<extra></extra>", uid="REG_BARS")]

        left_names = ["coefficient", "value"]
        left_ranges = ([-0.6, d - 0.4], [-reach, reach])

    static_left = len(fig.data)
    for trace in frame_left(0):
        fig.add_trace(trace)
    animated_left = list(range(static_left, len(fig.data)))

    for j in range(d):
        fig.add_trace(go.Scatter(x=full_alphas, y=full[:, j], mode="lines", name=f"θ{j + 1} path",
                                 line=dict(color=color(j), width=1.5), opacity=0.45, showlegend=False,
                                 xaxis="x2", yaxis="y2", hovertemplate=f"θ{j + 1}=%{{y:.4f}}<br>α=%{{x:.4g}}<extra></extra>",
                                 uid=f"REG_PATH_{j}"))
    fig.add_trace(go.Scatter(x=[penalty.alpha, penalty.alpha], y=[-reach, reach], mode="lines",
                             line=dict(color="#ffd166", width=1.5, dash="dash"), name="Estimator α",
                             xaxis="x2", yaxis="y2", hoverinfo="skip", uid="REG_ESTIMATOR_ALPHA"))

    def frame_right(t: int) -> list[go.Scatter]:
        return [
            go.Scatter(x=[alphas[t], alphas[t]], y=[-reach, reach], mode="lines", line=dict(color="#ef553b", width=1.5),
                       showlegend=False, xaxis="x2", yaxis="y2", hoverinfo="skip", uid="REG_CURRENT_ALPHA"),
            go.Scatter(x=[alphas[t]] * d, y=path[t], mode="markers", showlegend=False,
                       marker=dict(size=9, color=[color(j) for j in range(d)], line=dict(color="#ffffff", width=1.5)),
                       xaxis="x2", yaxis="y2", hovertemplate="θ=%{y:.4f}<extra></extra>", uid="REG_CURRENT"),
        ]

    first_right = len(fig.data)
    for trace in frame_right(0):
        fig.add_trace(trace)
    animated = animated_left + [first_right, first_right + 1]

    if penalty.name == "Ridge":
        objective = r"$\min_\theta\ \lVert y-X\theta\rVert^2+\alpha\lVert\theta\rVert_2^2$"
        constraint = r"$\Leftrightarrow\ \min_\theta\ \lVert y-X\theta\rVert^2\ \ \text{s.t.}\ \ \lVert\theta\rVert_2^2\le t(\alpha)$"
    else:
        rho = penalty.l1_ratio
        term = (
            r"\lVert\theta\rVert_1"
            if rho == 1
            else rf"\left({fmt(rho, 2)}\lVert\theta\rVert_1+\frac{{{fmt(1 - rho, 2)}}}{{2}}\lVert\theta\rVert_2^2\right)"
        )
        objective = rf"$\min_\theta\ \frac{{1}}{{2n}}\lVert y-X\theta\rVert^2+\alpha\,{term}$"
        constraint = (
            r"$\Leftrightarrow\ \min_\theta\ \lVert y-X\theta\rVert^2\ \ \text{s.t.}\ \ "
            + (r"\lVert\theta\rVert_1" if rho == 1 else r"P(\theta)")
            + r"\le t(\alpha)$"
        )

    if estimator.fit_intercept:
        objective = objective.replace(r"y-X\theta", r"y_c-X_c\theta")
        constraint = constraint.replace(r"y-X\theta", r"y_c-X_c\theta")
        objective = objective[:-1] + r"\quad (X_c,y_c\ \text{centered})$"

    def state(t: int) -> str:
        theta = path[t]
        zeros = int(np.sum(np.abs(theta) <= zero_tol))
        return (
            rf"$\alpha={alphas[t]:.4g}:\quad t={fmt(penalty.value(theta), dec)},\quad "
            rf"\text{{RSS}}={fmt(rss(theta), dec)},\quad \text{{zero coefficients}}={zeros}/{d}$"
        )

    frame_list = []
    for t in range(len(alphas)):
        frame_list.append(
            go.Frame(
                name=str(t),
                data=[*frame_left(t), *frame_right(t)],
                traces=animated,
                layout=go.Layout(annotations=annotation_rows([objective, constraint, state(t)], theme=theme)),
            )
        )
    fig.frames = frame_list
    finish_layout(
        fig,
        title=title,
        subtitle=(
            f"{penalty.name}: α falls from a strong penalty to the estimator's α = {penalty.alpha:.4g} · "
            + ("RSS is constant across the coefficient plane" if geometry and rank == 0
               else "the contour through θ(α) touches the penalty region" if geometry
               else "coefficient paths")
        ),
        annotations=[objective, constraint, state(0)],
        frame_names=[str(t) for t in range(len(alphas))],
        slider_labels=[f"{alpha:.3g}" for alpha in alphas],
        slider_prefix="α = ",
        frame_duration=frame_duration,
        feature_names=left_names,
        left_ranges=left_ranges,
        right_axes={
            "x": dict(title="α (penalty strength)", type="linear" if penalty.alpha == 0 else "log", autorange="reversed"),
            "y": dict(title="coefficient θⱼ", range=[-reach, reach]),
        },
        equal_scale=geometry,
        theme=theme,
    )
    if not geometry:
        fig.update_xaxes(tickmode="array", tickvals=list(range(d)), ticktext=feature_names, selector=dict(anchor="y"))
    record(
        fig,
        REGULARIZATION_META_KEY,
        {
            "estimator": penalty.name,
            "alpha": penalty.alpha,
            "l1_ratio": penalty.l1_ratio,
            "alphas": alphas.tolist(),
            "coefficients": path.tolist(),
            "least_squares": ols.tolist(),
            "rss": [rss(theta) for theta in path],
            "fit_intercept": bool(estimator.fit_intercept),
            "final_matches_estimator": bool(np.allclose(path[-1], np.ravel(estimator.coef_), rtol=1e-6, atol=1e-8)),
            "zero_counts": [int(np.sum(np.abs(row) <= zero_tol)) for row in path],
            "geometry": "constraint region in the coefficient plane" if geometry else "coefficient bars",
        },
    )
    return fig


__all__ = ["Penalty", "REGULARIZATION_META_KEY", "alpha_grid", "build_regularization_figure", "coefficient_path", "penalty_of"]
