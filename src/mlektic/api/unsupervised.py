"""Public API for the unsupervised lessons: K-Means, PCA, and Gaussian mixtures."""

from __future__ import annotations

from numbers import Real

import numpy as np

from ..visualization._lesson_pipeline import (
    final_estimator,
    model_matrix,
    plane_inverse,
    preprocessing,
    restore_plane,
)
from ..visualization.design import default_theme
from ..visualization.lesson_common import two_features
from ..visualization.unsupervised.density import build_dbscan_figure, build_hierarchy_figure
from ..visualization.unsupervised.embedding import (
    autoencoder_states,
    build_autoencoder_figure,
    build_tsne_figure,
    run_tsne,
)
from ..visualization.unsupervised.gmm import build_gmm_figure, replay_em
from ..visualization.unsupervised.kmeans import build_kmeans_figure, initial_centres, lloyd
from ..visualization.unsupervised.manifold import build_umap_figure, run_umap
from ..visualization.unsupervised.pca import build_pca_figure
from ..visualization.unsupervised.selection import build_kmeans_selection_figure, build_pca_reconstruction_figure
from ._lesson import check_count, check_fitted, finish_lesson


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


def _replay_plane(model, X, function, feature_names=None):
    raw, names = two_features(X, function)
    if feature_names is not None:
        custom = [str(column) for column in feature_names]
        if len(custom) != 2:
            raise ValueError(f"feature_names must contain exactly 2 names; got {len(custom)}.")
        names = custom
    matrix, _ = two_features(model_matrix(model, X), function)
    inverse = plane_inverse(model, raw, matrix)
    if preprocessing(model) is not None and inverse is None and feature_names is None:
        names = ["Transformed feature 1", "Transformed feature 2"]
    return final_estimator(model), matrix, names, inverse


def visualize_kmeans(
    trained_estimator,
    X,
    *,
    max_iter=None,
    dec=3,
    frame_duration=600,
    transition_duration=None,
    title=None,
    feature_names=None,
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
        feature_names: Optional sequence naming the two input features.
            DataFrame columns are used automatically when omitted.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    _require(final_estimator(trained_estimator), ("KMeans",), "visualize_kmeans")
    check_fitted(trained_estimator)
    trained_estimator, matrix, names, inverse = _replay_plane(
        trained_estimator, X, "visualize_kmeans", feature_names=feature_names
    )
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
    restore_plane(fig, inverse)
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
    feature_names=None,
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
        feature_names: Optional sequence naming the two input features.
            DataFrame columns are used automatically when omitted.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    _require(final_estimator(trained_estimator), ("PCA",), "visualize_pca")
    check_fitted(trained_estimator)
    trained_estimator, matrix, names, inverse = _replay_plane(
        trained_estimator, X, "visualize_pca", feature_names=feature_names
    )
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
    restore_plane(fig, inverse)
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
    feature_names=None,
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
        feature_names: Optional sequence naming the two input features.
            DataFrame columns are used automatically when omitted.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    _require(final_estimator(trained_estimator), ("GaussianMixture",), "visualize_gmm")
    check_fitted(trained_estimator)
    trained_estimator, matrix, names, inverse = _replay_plane(
        trained_estimator, X, "visualize_gmm", feature_names=feature_names
    )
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
    restore_plane(fig, inverse)
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


def visualize_dbscan(
    trained_estimator,
    X,
    *,
    max_frames=50,
    frame_duration=250,
    transition_duration=None,
    title=None,
    feature_names=None,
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
    """Animate DBSCAN growing its clusters through the ε-balls of core points.

    The replay follows scikit-learn's own expansion (points in index order,
    a stack of neighbours, the estimator's neighbour search), so it ends on
    the estimator's ``labels_``. Core points are drawn larger; the ε-balls of
    the core points expanded since the previous frame are outlined; points no
    cluster reaches become noise in the last frame.

    Args:
        trained_estimator: Fitted ``sklearn.cluster.DBSCAN``.
        X: The two-column input the estimator was fitted on.
        max_frames: Most expansion steps shown (evenly spaced).
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        feature_names: Optional sequence naming the two input features.
            DataFrame columns are used automatically when omitted.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    _require(final_estimator(trained_estimator), ("DBSCAN",), "visualize_dbscan")
    check_fitted(trained_estimator)
    trained_estimator, matrix, names, inverse = _replay_plane(
        trained_estimator, X, "visualize_dbscan", feature_names=feature_names
    )
    check_count("max_frames", max_frames, minimum=2)
    if matrix.shape[0] != len(trained_estimator.labels_):
        raise ValueError("X must be the data the estimator was fitted on.")
    fig = build_dbscan_figure(
        trained_estimator,
        matrix,
        feature_names=names,
        max_frames=max_frames,
        title=title if title is not None else "DBSCAN: clusters grow through core points",
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    restore_plane(fig, inverse)
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


def visualize_hierarchical(
    trained_estimator,
    X,
    *,
    max_frames=30,
    frame_duration=500,
    transition_duration=None,
    title=None,
    feature_names=None,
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
    """Animate agglomerative clustering as a falling cut through the dendrogram.

    The left panel colours the points by cluster (the six largest clusters
    get colours, smaller ones stay grey); the right panel draws the dendrogram
    of the same linkage and a cut that falls from many clusters to the
    estimator's ``n_clusters_``.

    Args:
        trained_estimator: Fitted ``sklearn.cluster.AgglomerativeClustering``
            with euclidean distances.
        X: The two-column input the estimator was fitted on.
        max_frames: Most cluster counts shown.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        feature_names: Optional sequence naming the two input features.
            DataFrame columns are used automatically when omitted.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    _require(final_estimator(trained_estimator), ("AgglomerativeClustering",), "visualize_hierarchical")
    check_fitted(trained_estimator)
    trained_estimator, matrix, names, inverse = _replay_plane(
        trained_estimator, X, "visualize_hierarchical", feature_names=feature_names
    )
    check_count("max_frames", max_frames, minimum=2)
    if str(getattr(trained_estimator, "metric", "euclidean")) not in {"euclidean", "None"}:
        raise ValueError("visualize_hierarchical draws euclidean linkage.")
    fig = build_hierarchy_figure(
        trained_estimator,
        matrix,
        feature_names=names,
        max_frames=max_frames,
        title=title if title is not None else "Agglomerative clustering: cutting the dendrogram",
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    restore_plane(fig, inverse)
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


def visualize_tsne(
    X,
    labels=None,
    *,
    perplexity=30.0,
    iterations=750,
    learning_rate=None,
    random_state=0,
    snapshots=50,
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
    """Animate t-SNE's optimisation of a two-dimensional embedding.

    scikit-learn's ``TSNE`` does not expose its intermediate embeddings, so
    this lesson runs its own exact t-SNE (early exaggeration ×12 for 250
    iterations, momentum, adaptive gains) and labels the figure as a
    reimplementation. The left panel shows the embedding at geometrically
    spaced iterations, each rescaled to unit spread; the right panel the
    Kullback–Leibler divergence. The cost is quadratic in the number of rows,
    so it is limited to 1000.

    Args:
        X: Input matrix (any number of columns).
        labels: Optional labels to colour the points (not used by t-SNE).
        perplexity: Effective number of neighbours of each point.
        iterations: Gradient steps.
        learning_rate: Step size; ``None`` uses ``max(n / 48, 50)``.
        random_state: Seed of the initial embedding.
        snapshots: Number of iterations recorded.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2 or not 5 <= matrix.shape[0] <= 1000:
        raise ValueError("visualize_tsne needs a matrix with 5 to 1000 rows.")
    if not isinstance(perplexity, Real) or not 1 <= perplexity < matrix.shape[0] - 1:
        raise ValueError("perplexity must be at least 1 and below the number of rows minus one.")
    check_count("iterations", iterations, minimum=1)
    check_count("snapshots", snapshots, minimum=2)
    _check_dec(dec)
    label_array = None if labels is None else np.asarray(labels).ravel()
    if label_array is not None and label_array.size != matrix.shape[0]:
        raise ValueError("labels must have one entry per row.")
    run = run_tsne(matrix, perplexity=float(perplexity), iterations=iterations, learning_rate=learning_rate,
                   random_state=random_state, snapshots=snapshots)
    fig = build_tsne_figure(
        run,
        label_array,
        perplexity=float(perplexity),
        title=title if title is not None else "t-SNE: matching neighbour probabilities",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


def visualize_autoencoder(
    model,
    encoder,
    X,
    history,
    labels=None,
    *,
    max_frames=40,
    dec=4,
    frame_duration=300,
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
    """Animate an autoencoder's latent codes and reconstruction error over training.

    ``history`` is ``TorchTrainingRecorder.to_history()`` from the training
    run. At each shown checkpoint the recorded parameters are loaded into
    ``model`` (and restored afterwards), ``encoder`` maps the data to codes,
    and ``model`` reconstructs it. A bottleneck wider than two is drawn on the
    principal axes of the final codes.

    Args:
        model: The full autoencoder (``torch.nn.Module``) whose output has the
            input's shape.
        encoder: The submodule (or callable) that returns the codes.
        X: Input rows, as an array.
        history: Recorder history with every parameter captured.
        labels: Optional labels to colour the codes.
        max_frames: Most checkpoints shown (evenly spaced).
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    if not isinstance(history, dict) or "steps" not in history or "parameters" not in history:
        raise TypeError("history must be TorchTrainingRecorder.to_history().")
    check_count("max_frames", max_frames, minimum=2)
    _check_dec(dec)
    matrix = np.asarray(X, dtype=np.float32)
    label_array = None if labels is None else np.asarray(labels).ravel()
    states = autoencoder_states(model, encoder, matrix, history, max_frames)
    fig = build_autoencoder_figure(
        states,
        label_array,
        title=title if title is not None else "Autoencoder: the latent space during training",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


def visualize_kmeans_selection(
    trained_estimator,
    X,
    *,
    ks=range(1, 11),
    dec=3,
    frame_duration=700,
    transition_duration=None,
    title=None,
    feature_names=None,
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
    """Compare K-Means fits for every k: the elbow of the inertia and the silhouette.

    Every frame fits a clone of the estimator with one ``k`` and draws its
    clusters, Voronoi cells, and the points whose silhouette is negative
    (closer on average to another cluster than to their own). The right panel
    plots inertia, which always falls, and the mean silhouette (right axis);
    the elbow (the point farthest below the chord of the inertia curve) is a
    dashed line and the estimator's own ``k`` a star.

    Args:
        trained_estimator: A ``KMeans`` (its settings are reused; ``n_clusters`` varies).
        X: Input matrix with two columns.
        ks: The numbers of clusters to compare, increasing.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        feature_names: Optional sequence naming the two input features.
            DataFrame columns are used automatically when omitted.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    _require(final_estimator(trained_estimator), ("KMeans",), "visualize_kmeans_selection")
    trained_estimator, matrix, names, inverse = _replay_plane(
        trained_estimator, X, "visualize_kmeans_selection", feature_names=feature_names
    )
    values = [int(k) for k in ks]
    if len(values) < 2 or values != sorted(set(values)) or values[0] < 1 or values[-1] > matrix.shape[0]:
        raise ValueError("ks must hold at least two increasing cluster counts between 1 and the number of rows.")
    _check_dec(dec)
    fig = build_kmeans_selection_figure(
        trained_estimator,
        matrix,
        ks=values,
        feature_names=names,
        title=title if title is not None else "How many clusters? Elbow and silhouette",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    restore_plane(fig, inverse)
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


def visualize_pca_reconstruction(
    trained_estimator,
    X,
    *,
    rows=None,
    image_shape=None,
    max_frames=30,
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
    """Rebuild data from its first k principal components, next to the scree plot.

    Each frame keeps ``k`` components, ``x̂ = x̄ + W_kᵀ W_k (x − x̄)``. With
    ``image_shape`` the left panel shows the chosen rows as images, originals
    on top and reconstructions below; otherwise it draws each row's feature
    values, original dotted and reconstruction solid. The right panel is the
    scree plot (share of the variance per component, the kept ones
    highlighted) with the cumulative share. The mean squared reconstruction
    error equals the variance of the components left out when the estimator
    keeps all of them.

    Args:
        trained_estimator: Fitted ``PCA``.
        X: Data with the estimator's number of features.
        rows: Indices of the rows to rebuild; ``None`` takes the first four.
        image_shape: ``(height, width)`` to draw each row as an image, or ``None``.
        max_frames: Most values of ``k``; more components are sampled geometrically.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    matrix = model_matrix(trained_estimator, X)
    check_fitted(trained_estimator)
    inverse = plane_inverse(trained_estimator, X, matrix)
    scores = None
    if preprocessing(trained_estimator) is not None:
        scores = trained_estimator.transform(X)
        if title is None:
            title = ("PCA: original values, errors in preprocessed coordinates" if inverse is not None
                     else "PCA: reconstruction in preprocessed coordinates")
    trained_estimator = final_estimator(trained_estimator)
    _require(trained_estimator, ("PCA",), "visualize_pca_reconstruction")
    if matrix.ndim != 2 or matrix.shape[1] != trained_estimator.n_features_in_:
        raise ValueError("X must have the estimator's number of features.")
    chosen = list(range(min(4, matrix.shape[0]))) if rows is None else [int(r) for r in rows]
    if not chosen or any(r < 0 or r >= matrix.shape[0] for r in chosen):
        raise ValueError("rows must be valid row indices of X.")
    if image_shape is not None:
        height_px, width_px = (int(v) for v in image_shape)
        if height_px * width_px != matrix.shape[1]:
            raise ValueError("image_shape must multiply to the number of features.")
        image_shape = (height_px, width_px)
    check_count("max_frames", max_frames, minimum=2)
    _check_dec(dec)
    count = int(trained_estimator.n_components_)
    ks = (list(range(1, count + 1)) if count <= max_frames
          else sorted(set(np.round(np.geomspace(1, count, max_frames)).astype(int).tolist())))
    fig = build_pca_reconstruction_figure(
        trained_estimator,
        matrix,
        ks=ks,
        inverse=inverse,
        scores=scores,
        rows=chosen,
        image_shape=image_shape,
        title=title if title is not None else "PCA: reconstruction from k components",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


def visualize_umap(
    X,
    labels=None,
    *,
    n_neighbors=15,
    min_dist=0.1,
    epochs=200,
    random_state=0,
    snapshots=40,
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
    """Animate UMAP's optimisation of a two-dimensional embedding (a labelled reimplementation).

    The lesson builds UMAP's fuzzy k-nearest-neighbour graph, fits the curve
    parameters ``a`` and ``b`` to ``min_dist``, starts from the graph's
    spectral embedding, and runs UMAP's stochastic gradient descent (edges
    attract, randomly drawn pairs repel, the step shrinking linearly). It does
    not use ``umap-learn``, which exposes no intermediate embeddings either,
    and processes each epoch's edges as one batch. The right panel plots the
    fuzzy-set cross-entropy, computed exactly over every pair, so the lesson
    accepts at most 1000 rows.

    Args:
        X: Data matrix with 5 to 1000 rows.
        labels: Optional class of every row, used only for colour.
        n_neighbors: Size of the neighbourhood graph.
        min_dist: How tightly UMAP may pack points (sets ``a`` and ``b``).
        epochs: Optimisation epochs.
        random_state: Seed of the start and of the negative samples.
        snapshots: Number of epochs shown, spaced geometrically.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        theme: Theme or skin name; ``None`` uses the default theme.
        format: ``"dashboard"``, ``"compact"``, or ``"report"``.
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
        size: Canvas preset, as in :func:`mlektic.visualize_lr`.
        width: Explicit width in pixels, overriding ``size``.
        height: Explicit height in pixels, overriding ``size``.
        responsive: Let Plotly resize the figure with its container.
        fit_width: Scale the figure down, never up, in a narrower container.
        reduced_motion: Show the final state without animation controls.
    """
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2 or not 5 <= matrix.shape[0] <= 1000:
        raise ValueError("visualize_umap needs a matrix with 5 to 1000 rows.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("X must contain only finite values.")
    check_count("n_neighbors", n_neighbors, minimum=2)
    if n_neighbors >= matrix.shape[0]:
        raise ValueError("n_neighbors must be below the number of rows.")
    if not isinstance(min_dist, Real) or not 0 <= min_dist < 3:
        raise ValueError("min_dist must be a number in [0, 3).")
    check_count("epochs", epochs, minimum=1)
    check_count("snapshots", snapshots, minimum=2)
    _check_dec(dec)
    label_array = None if labels is None else np.asarray(labels).ravel()
    if label_array is not None and label_array.size != matrix.shape[0]:
        raise ValueError("labels must have one entry per row.")
    run = run_umap(matrix, n_neighbors=int(n_neighbors), min_dist=float(min_dist), epochs=int(epochs),
                   random_state=random_state, snapshots=int(snapshots))
    fig = build_umap_figure(
        run,
        label_array,
        n_neighbors=int(n_neighbors),
        min_dist=float(min_dist),
        title=title if title is not None else "UMAP: pulling neighbours together, pushing the rest apart",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="unsupervised", **_visual(locals()))


__all__ = [
    "visualize_autoencoder",
    "visualize_dbscan",
    "visualize_gmm",
    "visualize_hierarchical",
    "visualize_kmeans",
    "visualize_kmeans_selection",
    "visualize_pca",
    "visualize_pca_reconstruction",
    "visualize_tsne",
    "visualize_umap",
]
