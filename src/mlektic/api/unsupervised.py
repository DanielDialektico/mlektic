"""Public API for the unsupervised lessons: K-Means, PCA, and Gaussian mixtures."""

from __future__ import annotations

from ..visualization.design import default_theme
from ..visualization.unsupervised.common import two_features
from ..visualization.unsupervised.gmm import build_gmm_figure, replay_em
from ..visualization.unsupervised.kmeans import build_kmeans_figure, initial_centres, lloyd
from ..visualization.unsupervised.pca import build_pca_figure
from ._lesson import check_count, finish_lesson


def _visual(kwargs):
    return {key: kwargs[key] for key in (
        "theme", "format", "density", "size", "width", "height", "responsive", "fit_width", "reduced_motion",
        "frame_duration", "transition_duration",
    )}


def _check_dec(dec):
    if not isinstance(dec, int) or isinstance(dec, bool) or dec < 0:
        raise ValueError("dec must be a non-negative integer.")


def _require(estimator, names, function):
    kind = type(estimator).__name__
    if kind not in names:
        raise TypeError(f"{function} expects a fitted {' or '.join(names)}; got {kind}.")


def visualize_kmeans(
    trained_estimator,
    X,
    *,
    max_iter=None,
    dec=3,
    frame_duration=600,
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
    """Animate K-Means as Lloyd's algorithm on two input features.

    Each iteration has two frames: the assignment step colours every point by
    its nearest centre (the shaded Voronoi cells), and the update step moves
    every centre to the mean of its points. The right panel plots the inertia
    ``J = Σ‖xᵢ − μ_cᵢ‖²`` after every half-step; it never increases.

    The replay starts where scikit-learn starts: the same k-means++ (or random)
    seeding with the estimator's ``random_state``, or its ``init`` array, and
    stops by the same rules. With ``n_init=1`` and an integer seed it
    reproduces the fit; otherwise the estimator's centres (open circles) may
    differ from where the replay ends, and the subtitle says so.

    Args:
        trained_estimator: Fitted ``sklearn.cluster.KMeans``.
        X: The two-column input the estimator was fitted on.
        max_iter: Most Lloyd iterations replayed; ``None`` uses the
            estimator's ``max_iter``.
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
    _require(trained_estimator, ("KMeans",), "visualize_kmeans")
    matrix, names = two_features(X, "visualize_kmeans")
    check_count("max_iter", max_iter, allow_none=True)
    _check_dec(dec)
    if matrix.shape[0] != len(trained_estimator.labels_):
        raise ValueError("X must be the data the estimator was fitted on.")
    centres, seeding = initial_centres(trained_estimator, matrix, trained_estimator.random_state)
    run = lloyd(
        matrix,
        centres,
        max_iter=int(trained_estimator.max_iter if max_iter is None else max_iter),
        tol=float(trained_estimator.tol),
        seeding=seeding,
    )
    fig = build_kmeans_figure(
        run,
        matrix,
        estimator_centres=trained_estimator.cluster_centers_,
        feature_names=names,
        title=title if title is not None else f"K-Means with k = {trained_estimator.n_clusters}",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


def visualize_pca(
    trained_estimator,
    X,
    *,
    frames=46,
    dec=3,
    frame_duration=90,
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
    """Animate the first principal component as the direction of largest variance.

    A direction ``w`` turns through the centred data from the second principal
    direction to the first; every point is projected onto it. The left panel
    draws the projections and their distances to the line; the right panel
    plots the variance of the projections against the angle. It rises from
    ``λ₂`` to ``λ₁``, the estimator's ``explained_variance_[0]``, while the
    mean squared distance falls by the same amount: their sum is the total
    variance.

    Args:
        trained_estimator: Fitted ``sklearn.decomposition.PCA``.
        X: The two-column input the estimator was fitted on.
        frames: Number of angles in the quarter-turn sweep.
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
    _require(trained_estimator, ("PCA",), "visualize_pca")
    matrix, names = two_features(X, "visualize_pca")
    check_count("frames", frames, minimum=2)
    _check_dec(dec)
    if getattr(trained_estimator, "n_features_in_", 2) != 2:
        raise ValueError("The PCA estimator must have been fitted on the same two columns.")
    fig = build_pca_figure(
        matrix,
        estimator=trained_estimator,
        feature_names=names,
        title=title if title is not None else "PCA: the direction of largest variance",
        frames=frames,
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


def visualize_gmm(
    trained_estimator,
    X,
    *,
    max_iter=None,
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
    """Animate a Gaussian mixture's expectation–maximisation on two input features.

    Every frame is one EM iteration: points take the colour of the component
    with the largest responsibility (faded where the responsibility is
    shared), every component is drawn as its mean and its 1σ and 2σ ellipses,
    and the right panel plots the mean log-likelihood, which never decreases.

    The replay is scikit-learn's own EM, advanced one warm-started iteration
    at a time from the same initialisation. With ``n_init=1`` and an integer
    ``random_state`` it is the estimator's fit, state for state.

    Args:
        trained_estimator: Fitted ``sklearn.mixture.GaussianMixture`` (any
            ``covariance_type``).
        X: The two-column input the estimator was fitted on.
        max_iter: Most EM iterations replayed; ``None`` uses the estimator's
            ``max_iter``.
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
    _require(trained_estimator, ("GaussianMixture",), "visualize_gmm")
    matrix, names = two_features(X, "visualize_gmm")
    check_count("max_iter", max_iter, allow_none=True)
    _check_dec(dec)
    states, converged = replay_em(trained_estimator, matrix, max_iter=max_iter)
    fig = build_gmm_figure(
        states,
        matrix,
        converged=converged,
        estimator=trained_estimator,
        feature_names=names,
        title=title if title is not None else f"Gaussian mixture with {trained_estimator.n_components} components (EM)",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


__all__ = ["visualize_gmm", "visualize_kmeans", "visualize_pca"]
