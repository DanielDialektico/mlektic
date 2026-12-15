r"""Gaussian mixtures as expectation–maximisation (EM).

Each iteration first computes the responsibilities

.. math::

    \gamma_{ik}=\frac{\pi_k\,\mathcal N(x_i\mid\mu_k,\Sigma_k)}
    {\sum_j\pi_j\,\mathcal N(x_i\mid\mu_j,\Sigma_j)}

(E step), then refits every component to the points weighted by them
(M step); the mean log-likelihood never decreases.  The replay is
scikit-learn's own EM: a clone of the estimator initialised with the same
settings and seed and advanced one iteration at a time with
``warm_start=True``.  The figure compares the final means, weights and covariances
with the fitted estimator.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import (
    annotation_rows,
    closed,
    color,
    ellipse,
    finish_layout,
    fmt,
    match_centres,
    padded_box,
    record,
)

GMM_META_KEY = "mlektic_gmm"
# Mahalanobis radii of the drawn ellipses; in 2D they hold 39% and 86% of a component.
RADII = (1.0, 2.0)


@dataclass
class EMState:
    """The mixture after one EM iteration (or its initialisation)."""

    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray  # (k, 2, 2) full matrices whatever covariance_type is
    responsibilities: np.ndarray
    log_likelihood: float


def full_covariances(estimator: Any) -> np.ndarray:
    """Per-component 2×2 covariance matrices for every ``covariance_type``."""
    kind = estimator.covariance_type
    k = len(estimator.weights_)
    covariances = np.asarray(estimator.covariances_, dtype=float)
    if kind == "full":
        return covariances.copy()
    if kind == "tied":
        return np.repeat(covariances[None, :, :], k, axis=0)
    if kind == "diag":
        return np.array([np.diag(row) for row in covariances])
    return np.array([value * np.eye(2) for value in covariances])  # spherical


def replay_em(estimator: Any, X: np.ndarray, *, max_iter: int | None = None) -> tuple[list[EMState], bool]:
    """Every EM state of scikit-learn's fit, from its initialisation."""
    from sklearn.base import clone
    from sklearn.exceptions import ConvergenceWarning

    limit = int(estimator.max_iter if max_iter is None else max_iter)
    replay = clone(estimator).set_params(warm_start=True, n_init=1, max_iter=0, verbose=0)
    states = []
    converged = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        replay.fit(X)  # initialisation only
        states.append(_state(replay, X))
        replay.set_params(max_iter=1)
        for _ in range(limit):
            replay.fit(X)
            states.append(_state(replay, X))
            if replay.converged_:
                converged = True
                break
    return states, converged


def _state(model: Any, X: np.ndarray) -> EMState:
    return EMState(
        weights=np.asarray(model.weights_, dtype=float).copy(),
        means=np.asarray(model.means_, dtype=float).copy(),
        covariances=full_covariances(model),
        responsibilities=model.predict_proba(X),
        log_likelihood=float(model.score(X)),
    )


def build_gmm_figure(
    states: list[EMState],
    X: np.ndarray,
    *,
    converged: bool,
    estimator: Any,
    feature_names: list[str],
    title: str,
    dec: int = 3,
    frame_duration: int = 400,
    theme: str | None = None,
) -> go.Figure:
    """Points by responsibility, 1σ/2σ ellipses, and the log-likelihood per iteration."""
    k = len(states[0].weights)
    final = states[-1]
    fitted_means = np.asarray(estimator.means_, dtype=float)
    order, distance = match_centres(final.means, fitted_means)
    scale = float(np.max(np.ptp(X, axis=0)))
    matches = bool(
        distance <= 1e-6 * max(scale, 1.0)
        and np.allclose(final.weights, np.asarray(estimator.weights_)[order], atol=1e-6)
        and np.allclose(final.covariances, full_covariances(estimator)[order], atol=1e-6)
    )
    reach = np.vstack([X] + [ellipse(s.means[j], s.covariances[j], RADII[-1]) for s in states[-1:] for j in range(k)])
    box = padded_box(reach, pad=0.05)
    likelihood = [state.log_likelihood for state in states]

    def points(state: EMState) -> list[go.Scatter]:
        winner = state.responsibilities.argmax(axis=1)
        strength = state.responsibilities.max(axis=1)
        confidence = np.ones_like(strength) if k == 1 else (strength - 1 / k) / (1 - 1 / k)
        traces = []
        for j in range(k):
            mask = winner == j
            members = X[mask]
            traces.append(
                go.Scatter(
                    x=members[:, 0].tolist() or [None], y=members[:, 1].tolist() or [None], mode="markers",
                    marker=dict(size=7, color=color(j), opacity=(0.25 + 0.75 * confidence[mask]).tolist() or 1.0,
                                line=dict(color="rgba(0,0,0,0.35)", width=0.6)),
                    customdata=strength[mask].tolist() or [None],
                    name=f"Component {j + 1}", legendgroup=f"component{j}",
                    hovertemplate=f"component {j + 1}<br>γ=%{{customdata:.3f}}<extra></extra>",
                    uid=f"GMM_POINTS_{j}",
                )
            )
        return traces

    def ellipses(state: EMState) -> list[go.Scatter]:
        traces = []
        for j in range(k):
            xs: list = []
            ys: list = []
            for radius in RADII:
                ring_x, ring_y = closed(ellipse(state.means[j], state.covariances[j], radius))
                xs += ring_x + [None]
                ys += ring_y + [None]
            traces.append(
                go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color(j), width=2), showlegend=False,
                           legendgroup=f"component{j}", hoverinfo="skip", name=f"Component {j + 1} 1σ, 2σ",
                           uid=f"GMM_ELLIPSE_{j}")
            )
        return traces

    def means(state: EMState) -> go.Scatter:
        return go.Scatter(
            x=state.means[:, 0], y=state.means[:, 1], mode="markers", name="Means μₖ",
            marker=dict(symbol="x", size=14, color=[color(j) for j in range(k)], line=dict(color="#111111", width=1.5)),
            customdata=state.weights, hovertemplate="μ=(%{x:.3f}, %{y:.3f})<br>π=%{customdata:.3f}<extra></extra>",
            uid="GMM_MEANS",
        )

    def curve(upto: int) -> go.Scatter:
        return go.Scatter(x=list(range(upto + 1)), y=likelihood[: upto + 1], mode="lines+markers",
                          name="Log-likelihood ℓ", line=dict(width=2.5), marker=dict(size=6),
                          xaxis="x2", yaxis="y2", hovertemplate="iteration %{x}<br>ℓ=%{y:.4f}<extra></extra>",
                          uid="GMM_LIKELIHOOD")

    def state_text(t: int) -> str:
        state = states[t]
        weights = r",\ ".join(fmt(value, 2) for value in state.weights)
        label = r"\text{initialisation}" if t == 0 else rf"t={t}"
        return (
            rf"${label}:\quad \ell=\frac{{1}}{{n}}\sum_i\log p(x_i)={fmt(state.log_likelihood, dec)},\quad "
            rf"\pi=({weights})$"
        )

    covariance = {
        "full": r"\Sigma_k=C_k",
        "diag": r"\Sigma_k=\operatorname{Diag}(\operatorname{diag} C_k)",
        "spherical": r"\Sigma_k=\frac{\operatorname{tr}(C_k)}{2}I",
        "tied": r"\Sigma=\frac{1}{n}\sum_k N_k C_k",
    }[estimator.covariance_type]
    equations = [
        r"$\text{E: }\ \gamma_{ik}=\frac{\pi_k\,\mathcal{N}(x_i\mid\mu_k,\Sigma_k)}"
        r"{\sum_j\pi_j\,\mathcal{N}(x_i\mid\mu_j,\Sigma_j)},\quad N_k=\sum_i\gamma_{ik},\quad "
        r"\text{M: }\ \pi_k=N_k/n,\quad \mu_k=\sum_i\gamma_{ik}x_i/N_k$",
        r"$C_k=\sum_i\gamma_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top/N_k,\quad "
        + covariance + rf"+\epsilon I,\quad \epsilon={estimator.reg_covar:g}$",
    ]

    fig = go.Figure()
    for trace in [*points(states[0]), *ellipses(states[0]), means(states[0])]:
        fig.add_trace(trace)
    fig.add_trace(
        go.Scatter(x=fitted_means[:, 0], y=fitted_means[:, 1], mode="markers", name="Fitted means",
                   marker=dict(symbol="circle-open", size=20, color="#ffd166", line=dict(width=2.5)),
                   hovertemplate="fitted μ=(%{x:.3f}, %{y:.3f})<extra></extra>", uid="GMM_FITTED")
    )
    fig.add_trace(curve(0))
    animated = list(range(2 * k + 1)) + [2 * k + 2]
    frames = []
    for t, state in enumerate(states):
        frames.append(
            go.Frame(
                name=str(t),
                data=[*points(state), *ellipses(state), means(state), curve(t)],
                traces=animated,
                layout=go.Layout(annotations=annotation_rows([*equations, state_text(t)], theme=theme)),
            )
        )
    fig.frames = frames
    span = max(likelihood) - min(likelihood) or 1.0
    exact = (
        matches and int(estimator.n_init) == 1 and len(states) - 1 == estimator.n_iter_
        and isinstance(estimator.random_state, (int, np.integer)) and not estimator.warm_start
    )
    subtitle = (
        f"scikit-learn's EM replayed from its initialisation ({estimator.init_params}, "
        f"{estimator.covariance_type} covariances) · {len(states) - 1} iterations · "
        + ("reaches the estimator's components" if matches else "ends at different components than the estimator")
        + " · ellipses at 1σ and 2σ"
    )
    finish_layout(
        fig,
        title=title,
        subtitle=subtitle,
        annotations=[*equations, state_text(0)],
        frame_names=[str(t) for t in range(len(states))],
        slider_labels=[str(t) for t in range(len(states))],
        slider_prefix="Iteration: ",
        frame_duration=frame_duration,
        feature_names=feature_names,
        left_ranges=box,
        right_axes={
            "x": dict(title="EM iteration", range=[-0.5, len(states) - 0.5]),
            "y": dict(title="mean log-likelihood ℓ", range=[min(likelihood) - 0.08 * span, max(likelihood) + 0.08 * span]),
        },
        theme=theme,
    )
    record(
        fig,
        GMM_META_KEY,
        {
            "replay": "scikit-learn EM, one warm-started iteration at a time",
            "covariance_type": estimator.covariance_type,
            "reg_covar": float(estimator.reg_covar),
            "init_params": estimator.init_params,
            "iterations": len(states) - 1,
            "converged": bool(converged),
            "log_likelihood": likelihood,
            "monotone": bool(np.all(np.diff(likelihood) >= -1e-9)),
            "final_means": final.means.tolist(),
            "final_weights": final.weights.tolist(),
            "estimator_means": fitted_means.tolist(),
            "max_distance_to_estimator": distance,
            "matches_estimator": matches,
            "exact_replay": bool(exact),
            "ellipse_radii": list(RADII),
        },
    )
    return fig


__all__ = ["GMM_META_KEY", "EMState", "build_gmm_figure", "full_covariances", "replay_em"]
