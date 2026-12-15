"""Public API for the supervised lessons."""

from __future__ import annotations

from numbers import Real

import numpy as np

from ..visualization.design import default_theme
from ..visualization.supervised.bias_variance import build_bias_variance_figure
from ..visualization.supervised.regularization import build_regularization_figure, penalty_of
from ..visualization.supervised.threshold import build_threshold_figure
from ._lesson import check_count, finish_lesson

_VISUAL = (
    "theme", "format", "density", "size", "width", "height", "responsive", "fit_width", "reduced_motion",
    "frame_duration", "transition_duration",
)


def _visual(values):
    return {key: values[key] for key in _VISUAL}


def _check_dec(dec):
    if not isinstance(dec, int) or isinstance(dec, bool) or dec < 0:
        raise ValueError("dec must be a non-negative integer.")


def _names(X, count):
    if hasattr(X, "columns"):
        return [str(column) for column in X.columns]
    return [f"x{chr(0x2080 + j + 1)}" if j < 9 else f"x{j + 1}" for j in range(count)]


def _matrix(X, y):
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    target = np.asarray(y).ravel()
    if matrix.ndim != 2 or matrix.shape[0] != target.shape[0]:
        raise ValueError("X must be a matrix with one row per target.")
    return matrix, target


def visualize_regularization(
    trained_estimator,
    X,
    y,
    *,
    frames=40,
    dec=3,
    frame_duration=150,
    transition_duration=None,
    title=None,
    theme=None,
    format="dashboard",
    density=None,
    size="default",
    width=None,
    height=None,
    responsive=False,
    fit_width=True,
    reduced_motion=False,
):
    """Animate a Ridge, Lasso, or ElasticNet regularization path down to the estimator's α.

    Every frame refits a clone of the estimator at a smaller ``α``. The right
    panel draws every coefficient's path against ``α`` (log scale, strongest
    penalty on the left). With two inputs the left panel is the coefficient
    plane: the least-squares solution ``θ̂``, the residual-sum-of-squares
    contours around it, the penalty region at the current ``α`` (circle,
    diamond, or rounded diamond) and the contour that touches it at ``θ(α)``.
    Lasso's diamond meets the contours at a corner, which is why its
    coefficients become exactly zero. With any other number of inputs the left
    panel is a bar per coefficient. The last frame is the estimator's own fit.

    Args:
        trained_estimator: Fitted ``Ridge``, ``Lasso``, or ``ElasticNet``.
        X: Input matrix.
        y: Targets.
        frames: Number of ``α`` values from the strong penalty to the estimator's.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: ``"essential"``, ``"academic"``, ``"complete"``, or ``None``.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    matrix, target = _matrix(X, y)
    penalty = penalty_of(trained_estimator, matrix.shape[0])
    check_count("frames", frames, minimum=2)
    _check_dec(dec)
    if np.ndim(trained_estimator.coef_) != 1:
        raise ValueError("visualize_regularization supports one target.")
    fig = build_regularization_figure(
        trained_estimator,
        matrix,
        target.astype(float),
        feature_names=_names(X, matrix.shape[1]),
        frames=frames,
        title=title if title is not None else f"{penalty.name} regularization path",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


def visualize_bias_variance(
    X,
    y,
    *,
    degrees=range(1, 13),
    estimator=None,
    validation_size=0.3,
    random_state=0,
    dec=3,
    frame_duration=500,
    transition_duration=None,
    title=None,
    theme=None,
    format="dashboard",
    density=None,
    size="default",
    width=None,
    height=None,
    responsive=False,
    fit_width=True,
    reduced_motion=False,
):
    """Animate training and validation error as a polynomial's degree grows.

    For every degree a pipeline of polynomial features, standardisation, and
    ``estimator`` (least squares by default) is fitted to a training split. The
    left panel draws the fitted curve over the training points and the held-out
    validation points (open circles); the right panel draws both mean squared
    errors against the degree, with the lowest validation error marked.

    Args:
        X: One input column (or a 1D array).
        y: Targets.
        degrees: Polynomial degrees, in order.
        estimator: Unfitted regressor for the last pipeline step, for example
            ``Ridge(alpha=1e-3)``; ``None`` uses ``LinearRegression``.
        validation_size: Fraction of rows held out.
        random_state: Seed of the split.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: ``"essential"``, ``"academic"``, ``"complete"``, or ``None``.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    matrix, target = _matrix(X, y)
    if matrix.shape[1] != 1:
        raise ValueError("visualize_bias_variance draws one input, so X must have one column.")
    degree_list = [int(degree) for degree in degrees]
    if not degree_list or any(degree < 1 for degree in degree_list) or len(set(degree_list)) != len(degree_list):
        raise ValueError("degrees must be distinct integers of at least 1.")
    if not isinstance(validation_size, Real) or not 0 < validation_size < 1:
        raise ValueError("validation_size must be a fraction between 0 and 1.")
    _check_dec(dec)
    fig = build_bias_variance_figure(
        matrix[:, 0],
        target.astype(float),
        degrees=degree_list,
        estimator=estimator,
        validation_size=float(validation_size),
        random_state=random_state,
        feature_name=_names(X, 1)[0],
        title=title if title is not None else "Bias and variance: polynomial degree",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


def visualize_threshold(
    trained_estimator,
    X,
    y,
    *,
    frames=50,
    dec=3,
    frame_duration=150,
    transition_duration=None,
    title=None,
    theme=None,
    format="dashboard",
    density=None,
    size="default",
    width=None,
    height=None,
    responsive=False,
    fit_width=True,
    reduced_motion=False,
):
    """Animate a binary classifier's decision threshold with ROC, precision–recall, and confusion matrix.

    The threshold ``τ`` falls from above the highest score to below the
    lowest. The top-left panel shows the score distribution of each class
    with ``τ``; the ROC and precision–recall curves carry a moving point; the
    confusion matrix updates its counts. The estimator's own threshold
    (probability 0.5, or decision value 0) is a star on both curves.

    Args:
        trained_estimator: Fitted binary classifier with ``predict_proba`` or
            ``decision_function``.
        X: Input matrix (for example a held-out test set).
        y: True labels.
        frames: Number of thresholds.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: ``"essential"``, ``"academic"``, ``"complete"``, or ``None``.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    check_count("frames", frames, minimum=2)
    _check_dec(dec)
    target = np.asarray(y).ravel()
    fig = build_threshold_figure(
        trained_estimator,
        X,
        target,
        frames=frames,
        title=title if title is not None else "Decision threshold: ROC, precision–recall, confusion matrix",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


__all__ = ["visualize_bias_variance", "visualize_regularization", "visualize_threshold"]
