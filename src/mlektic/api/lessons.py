"""Public API for the supervised lessons."""

from __future__ import annotations

from numbers import Real

import numpy as np

from ..visualization._lesson_pipeline import final_estimator, model_matrix, preprocessing
from ..visualization.design import default_theme
from ..visualization.supervised.bias_variance import build_bias_variance_figure
from ..visualization.supervised.calibration import build_calibration_figure
from ..visualization.supervised.generative import KINDS, balanced_order, build_gaussian_figure
from ..visualization.supervised.kernel_lift import build_svm_lift_figure
from ..visualization.supervised.neighbors import build_knn_figure, build_svm_figure
from ..visualization.supervised.perceptron import build_perceptron_figure, replay_perceptron
from ..visualization.supervised.regularization import build_regularization_figure, penalty_of
from ..visualization.supervised.threshold import build_threshold_figure
from ..visualization.supervised.trees import build_boosting_figure, build_tree_figure
from ._lesson import check_count, check_fitted, finish_lesson

_VISUAL = (
    "theme", "format", "density", "size", "width", "height", "responsive", "fit_width", "reduced_motion",
    "frame_duration", "transition_duration",
)


def _visual(values):
    return {key: values[key] for key in _VISUAL}


def _check_dec(dec):
    if not isinstance(dec, int) or isinstance(dec, bool) or dec < 0:
        raise ValueError("dec must be a non-negative integer.")


def _names(X, count, feature_names=None):
    if feature_names is not None:
        names = [str(column) for column in feature_names]
        if len(names) != count:
            raise ValueError(f"feature_names must contain exactly {count} name(s); got {len(names)}.")
        return names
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
        feature_names: Optional sequence naming the input features. DataFrame
            columns are used automatically when omitted.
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
    matrix, target = _matrix(X, y)
    names = _names(X, matrix.shape[1], feature_names)
    check_fitted(trained_estimator)
    if preprocessing(trained_estimator) is not None:
        matrix = model_matrix(trained_estimator, X)
        names = [f"Transformed feature {j + 1}" for j in range(matrix.shape[1])]
    trained_estimator = final_estimator(trained_estimator)
    penalty = penalty_of(trained_estimator, matrix.shape[0])
    check_count("frames", frames, minimum=2)
    _check_dec(dec)
    if np.ndim(trained_estimator.coef_) != 1:
        raise ValueError("visualize_regularization supports one target.")
    fig = build_regularization_figure(
        trained_estimator,
        matrix,
        target.astype(float),
        feature_names=names,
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
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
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
        density: Recorded in ``layout.meta["mlektic_visual"]``; lesson layouts stay compact.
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


def _two_column_classifier(trained_estimator, X, y, function):
    matrix, target = _matrix(X, y)
    if matrix.shape[1] != 2:
        raise ValueError(f"{function} draws decision regions, so X must have exactly two columns.")
    if not hasattr(trained_estimator, "classes_"):
        raise TypeError(f"{function} expects a fitted classifier.")
    return matrix, target


def _is_forest(model):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    return isinstance(final_estimator(model), (RandomForestClassifier, RandomForestRegressor))


def visualize_tree(
    trained_estimator,
    X,
    y,
    *,
    dec=3,
    frame_duration=900,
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
    """Animate a fitted decision tree grown one depth at a time.

    A random forest is shown as the average of successive fitted trees.
    For a single tree, every frame is the fitted tree cut at one depth. For a classifier on two
    inputs the left panel shades each leaf's rectangle with its majority
    class; for a regressor on one input it draws the step function. The right
    panel plots the weighted impurity of the leaves and the training score per
    depth, and the state line names the best new split of each level and its
    impurity decrease.

    Args:
        trained_estimator: Fitted ``DecisionTreeClassifier`` (two inputs) or
            ``DecisionTreeRegressor`` (one input).
        X: Input matrix.
        y: Targets or labels.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        feature_names: Optional sequence naming the input features. DataFrame
            columns are used automatically when omitted.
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
    if _is_forest(trained_estimator):
        return visualize_boosting(
            trained_estimator, X, y, dec=dec, title=title, feature_names=feature_names, **_visual(locals())
        )
    kind = type(final_estimator(trained_estimator)).__name__
    if kind not in {"DecisionTreeClassifier", "DecisionTreeRegressor"}:
        raise TypeError(f"visualize_tree expects a fitted DecisionTreeClassifier or DecisionTreeRegressor; got {kind}.")
    check_fitted(trained_estimator)
    matrix, target = _matrix(X, y)
    expected = 2 if kind == "DecisionTreeClassifier" else 1
    if matrix.shape[1] != expected:
        raise ValueError(f"visualize_tree draws a {kind} on {expected} input column(s).")
    if final_estimator(trained_estimator).n_outputs_ != 1:
        raise ValueError("visualize_tree supports one output.")
    _check_dec(dec)
    fig = build_tree_figure(
        trained_estimator,
        matrix,
        target if expected == 2 else target.astype(float),
        feature_names=_names(X, matrix.shape[1], feature_names),
        title=title if title is not None else "Decision tree, one depth at a time",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


def visualize_boosting(
    trained_estimator,
    X,
    y,
    *,
    max_frames=40,
    dec=3,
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
    """Animate a boosting ensemble stage by stage from its recorded staged predictions.

    ``staged_predict`` is scikit-learn's own record of the ensemble after each
    stage, so every frame is a genuine state of the fitted model. A regressor
    (one input) shows the prediction curve and its residuals; a classifier
    (two inputs) shows its decision regions. The right panel plots the
    training error per stage on a log axis. Frames are spaced geometrically,
    so early stages, which change the most, get more of them.

    Args:
        trained_estimator: Fitted ``GradientBoostingRegressor``,
            ``GradientBoostingClassifier``, ``AdaBoostRegressor``, or
            ``AdaBoostClassifier``.
        X: Input matrix.
        y: Targets or labels.
        max_frames: Most stages shown.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        feature_names: Optional sequence naming the input features. DataFrame
            columns are used automatically when omitted.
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
    if not hasattr(final_estimator(trained_estimator), "staged_predict") and not _is_forest(trained_estimator):
        raise TypeError("visualize_boosting expects a fitted ensemble with staged_predict.")
    check_fitted(trained_estimator)
    matrix, target = _matrix(X, y)
    classifier = hasattr(trained_estimator, "classes_")
    expected = 2 if classifier else 1
    if matrix.shape[1] != expected:
        shape = "a classifier on two input columns" if classifier else "a regressor on one input column"
        raise ValueError(f"visualize_boosting draws {shape}.")
    check_count("max_frames", max_frames, minimum=2)
    _check_dec(dec)
    fig = build_boosting_figure(
        trained_estimator,
        matrix,
        target if classifier else target.astype(float),
        feature_names=_names(X, matrix.shape[1], feature_names),
        max_frames=max_frames,
        title=title if title is not None else f"{type(final_estimator(trained_estimator)).__name__}, stage by stage",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


def visualize_knn(
    trained_estimator,
    X,
    y,
    *,
    ks=None,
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
    """Animate k-nearest-neighbour decision regions as k grows.

    Every frame refits a clone of the estimator with another ``k``. The left
    panel shows the decision regions over the training points; the right
    panel compares training accuracy (1 at ``k = 1``) with five-fold
    cross-validated accuracy, and stars the estimator's own ``k``.

    Args:
        trained_estimator: Fitted ``KNeighborsClassifier`` on two inputs.
        X: Input matrix with two columns.
        y: Labels.
        ks: Values of ``k`` in order; ``None`` uses 1 to ``max(15, 2k)``.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        feature_names: Optional sequence naming the input features. DataFrame
            columns are used automatically when omitted.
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
    if type(final_estimator(trained_estimator)).__name__ != "KNeighborsClassifier":
        raise TypeError("visualize_knn expects a fitted KNeighborsClassifier.")
    check_fitted(trained_estimator)
    matrix, target = _two_column_classifier(trained_estimator, X, y, "visualize_knn")
    if ks is None:
        k_values = list(range(1, max(15, 2 * int(final_estimator(trained_estimator).n_neighbors)) + 1))
    else:
        k_values = [int(k) for k in ks]
    if not k_values or min(k_values) < 1 or max(k_values) > len(target) - 1:
        raise ValueError("ks must be integers from 1 to the number of rows minus one.")
    _check_dec(dec)
    fig = build_knn_figure(
        trained_estimator,
        matrix,
        target,
        ks=k_values,
        feature_names=_names(X, 2, feature_names),
        title=title if title is not None else "k-nearest neighbours as k grows",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


def visualize_svm(
    trained_estimator,
    X,
    y,
    *,
    frames=20,
    dec=3,
    frame_duration=400,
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
    """Animate a support-vector classifier's margin as C rises to the estimator's.

    Every frame refits a clone of the estimator with a larger ``C``, from 1/100
    of the estimator's to its own. The left panel shades ``f(x)``, draws the
    boundary ``f(x) = 0`` and the margins ``f(x) = ±1``, and circles the
    support vectors; the right panel plots the fraction of support vectors and
    the training accuracy. With a linear kernel the state line also gives the
    margin width ``2/‖w‖``.

    Args:
        trained_estimator: Fitted binary ``SVC`` on two inputs.
        X: Input matrix with two columns.
        y: Labels.
        frames: Number of ``C`` values.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        feature_names: Optional sequence naming the input features. DataFrame
            columns are used automatically when omitted.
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
    if type(final_estimator(trained_estimator)).__name__ != "SVC":
        raise TypeError("visualize_svm expects a fitted SVC.")
    check_fitted(trained_estimator)
    matrix, target = _two_column_classifier(trained_estimator, X, y, "visualize_svm")
    if len(trained_estimator.classes_) != 2:
        raise ValueError("visualize_svm draws one margin, so the SVC must be binary.")
    check_count("frames", frames, minimum=2)
    _check_dec(dec)
    svc = final_estimator(trained_estimator)
    C = float(svc.C)
    fig = build_svm_figure(
        trained_estimator,
        matrix,
        target,
        Cs=np.geomspace(C / 100.0, C, frames),
        feature_names=_names(X, 2, feature_names),
        title=title if title is not None else f"Support-vector margin ({svc.kernel} kernel)",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


def visualize_calibration(
    trained_estimator,
    X,
    y,
    *,
    n_bins=10,
    strategy="uniform",
    dec=3,
    frame_duration=700,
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
    """Build a binary classifier's reliability diagram one probability bin at a time.

    The predicted probabilities of the positive class are binned (``uniform``
    or ``quantile``, as in ``sklearn.calibration.calibration_curve``); every
    frame adds one bin's point (mean predicted probability against observed
    fraction of positives) and its share of the expected calibration error.
    The right panel is the histogram of the probabilities with the current bin
    highlighted. Points above the diagonal are under-confident, below it
    over-confident.

    Args:
        trained_estimator: Fitted binary classifier with ``predict_proba``.
        X: Input matrix (for example a held-out test set).
        y: True labels.
        n_bins: Number of bins.
        strategy: ``"uniform"`` (equal widths) or ``"quantile"`` (equal counts).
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
    if not hasattr(trained_estimator, "predict_proba") or not hasattr(trained_estimator, "classes_"):
        raise TypeError("visualize_calibration expects a fitted classifier with predict_proba.")
    if len(trained_estimator.classes_) != 2:
        raise ValueError("visualize_calibration supports binary classifiers.")
    if strategy not in ("uniform", "quantile"):
        raise ValueError('strategy must be "uniform" or "quantile".')
    check_count("n_bins", n_bins, minimum=2)
    _check_dec(dec)
    target = np.asarray(y).ravel()
    probabilities = np.asarray(trained_estimator.predict_proba(X))[:, 1]
    if probabilities.shape[0] != target.shape[0]:
        raise ValueError("X and y must have the same number of rows.")
    fig = build_calibration_figure(
        probabilities,
        (target == trained_estimator.classes_[1]).astype(float),
        n_bins=int(n_bins),
        strategy=strategy,
        title=title if title is not None else "Calibration: does a predicted 0.7 come true 70% of the time?",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


def visualize_gaussian_classifier(
    trained_estimator,
    X,
    y,
    *,
    frames=20,
    random_state=0,
    dec=3,
    frame_duration=400,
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
    """Show how LDA, QDA, or Gaussian naive Bayes estimates its class Gaussians from more and more points.

    All three classify with Bayes' rule over one Gaussian per class and differ
    in the covariance they allow: one shared matrix (LDA, linear boundaries),
    one per class (QDA, quadratic boundaries), or a diagonal one per class
    (naive Bayes). Every frame refits a clone on the first ``m`` points of a
    class-balanced shuffled order and draws the class means, the 1σ and 2σ
    ellipses, and the predicted regions; the last frame uses every point,
    which is the estimator's own fit. The right panel compares accuracy on the
    points used with accuracy on all of them.

    Args:
        trained_estimator: Fitted ``LinearDiscriminantAnalysis``,
            ``QuadraticDiscriminantAnalysis``, or ``GaussianNB`` on two inputs.
        X: Input matrix with two columns (the data the estimator was fitted on).
        y: Labels.
        frames: Number of sample sizes ``m``.
        random_state: Seed of the order in which points are added.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        feature_names: Optional sequence naming the input features. DataFrame
            columns are used automatically when omitted.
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
    kind = type(final_estimator(trained_estimator)).__name__
    if kind not in KINDS:
        raise TypeError("visualize_gaussian_classifier expects a fitted LinearDiscriminantAnalysis, "
                        "QuadraticDiscriminantAnalysis, or GaussianNB.")
    check_fitted(trained_estimator)
    matrix, target = _two_column_classifier(trained_estimator, X, y, "visualize_gaussian_classifier")
    check_count("frames", frames, minimum=2)
    _check_dec(dec)
    classes = len(trained_estimator.classes_)
    # QDA needs three points per class to estimate a 2 × 2 covariance; start where every model can.
    start = min(len(matrix), 3 * classes)
    if np.min(np.unique(target, return_counts=True)[1]) < 3:
        raise ValueError("visualize_gaussian_classifier needs at least three points of every class.")
    sizes = sorted(set(np.round(np.geomspace(start, len(matrix), frames)).astype(int).tolist()))
    fig = build_gaussian_figure(
        trained_estimator,
        matrix,
        target,
        sizes=sizes,
        order=balanced_order(target, random_state),
        feature_names=_names(X, 2, feature_names),
        title=title if title is not None else f"{KINDS[kind]}: Gaussian class models",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


def visualize_perceptron(
    estimator,
    X,
    y,
    *,
    epochs=10,
    max_frames=60,
    random_state=0,
    dec=3,
    frame_duration=350,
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
    """Replay the perceptron rule one mistake at a time.

    A clone of the estimator is fed one point at a time with ``partial_fit``,
    so every update is scikit-learn's own: a misclassified point moves the
    boundary towards itself, ``w ← w + η yᵢ xᵢ``. Each frame is one update:
    the boundary before and after, the point that caused it, the predicted
    half-plane, and the points still misclassified; the right panel counts
    them. The replay stops after an epoch without updates (on separable data
    it always does) or after ``epochs`` epochs.

    Args:
        estimator: A ``Perceptron`` (fitted or not; only its settings are used).
        X: Input matrix with two columns.
        y: Binary labels.
        epochs: Most passes over the data.
        max_frames: Most updates shown; longer runs are subsampled evenly.
        random_state: Seed of the order of each epoch when the estimator shuffles.
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        feature_names: Optional sequence naming the input features. DataFrame
            columns are used automatically when omitted.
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
    names = _names(X, 2, feature_names)
    prefix = preprocessing(estimator)
    if prefix is not None:
        from sklearn.base import clone
        from sklearn.exceptions import NotFittedError
        from sklearn.utils.validation import check_is_fitted

        try:
            check_is_fitted(prefix)
            X = model_matrix(estimator, X)
        except NotFittedError:
            fitted_prefix = clone(prefix).fit(X, np.asarray(y).ravel())
            transformed = fitted_prefix.transform(X.copy() if hasattr(X, "copy") else X)
            X = np.asarray(transformed.toarray() if hasattr(transformed, "toarray") else transformed, dtype=float)
        names = ["Transformed feature 1", "Transformed feature 2"] if feature_names is None else names
    estimator = final_estimator(estimator)
    if type(estimator).__name__ != "Perceptron":
        raise TypeError("visualize_perceptron expects a Perceptron.")
    matrix, target = _matrix(X, y)
    if matrix.shape[1] != 2:
        raise ValueError("visualize_perceptron draws the input plane, so X must have exactly two columns.")
    if len(np.unique(target)) != 2:
        raise ValueError("visualize_perceptron draws one boundary, so y must have exactly two classes.")
    check_count("epochs", epochs, minimum=1)
    check_count("max_frames", max_frames, minimum=2)
    _check_dec(dec)
    run = replay_perceptron(estimator, matrix, target, epochs=int(epochs), random_state=random_state)
    fig = build_perceptron_figure(
        run,
        matrix,
        target,
        eta=float(estimator.eta0),
        max_frames=int(max_frames),
        feature_names=names,
        title=title if title is not None else "Perceptron: learning from mistakes",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


def visualize_svm_lift(
    trained_estimator,
    X,
    y,
    *,
    lift_frames=25,
    turn_frames=25,
    dec=3,
    frame_duration=120,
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
    """Lift a kernel SVM's inputs to the height ``f(x)`` so its curved boundary becomes a flat cut.

    The points and the decision surface ``z = f(x)`` rise from the input plane
    to their heights; then the camera turns to a low side view. The boundary
    is where the surface crosses the plane ``f = 0`` and the margins where it
    crosses ``f = ±1``; support vectors are drawn larger. 3D frames redraw
    WebGL, so they play more slowly than the 2D lessons.

    Args:
        trained_estimator: Fitted binary ``SVC`` on two inputs.
        X: Input matrix with two columns.
        y: Labels.
        lift_frames: Frames that raise the points from height 0 to ``f(x)``.
        turn_frames: Frames that turn the camera afterwards (0 for none).
        dec: Decimal places in the state equation.
        frame_duration: Display time per frame in milliseconds.
        transition_duration: Visual interpolation between frames, or ``None``.
        title: Optional figure title.
        feature_names: Optional sequence naming the input features. DataFrame
            columns are used automatically when omitted.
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
    if type(final_estimator(trained_estimator)).__name__ != "SVC":
        raise TypeError("visualize_svm_lift expects a fitted SVC.")
    check_fitted(trained_estimator)
    matrix, target = _two_column_classifier(trained_estimator, X, y, "visualize_svm_lift")
    if len(trained_estimator.classes_) != 2:
        raise ValueError("visualize_svm_lift draws one surface, so the SVC must be binary.")
    check_count("lift_frames", lift_frames, minimum=2)
    check_count("turn_frames", turn_frames, minimum=0)
    _check_dec(dec)
    fig = build_svm_lift_figure(
        trained_estimator,
        matrix,
        target,
        lift_frames=int(lift_frames),
        reduced_motion=reduced_motion,
        turn_frames=int(turn_frames),
        feature_names=_names(X, 2, feature_names),
        title=title if title is not None else f"Kernel lift: the {final_estimator(trained_estimator).kernel} SVM in 3D",
        dec=dec,
        frame_duration=int(frame_duration),
        theme=default_theme(theme),
    )
    return finish_lesson(fig, family="lesson", **_visual(locals()))


__all__ = [
    "visualize_bias_variance",
    "visualize_boosting",
    "visualize_calibration",
    "visualize_gaussian_classifier",
    "visualize_knn",
    "visualize_perceptron",
    "visualize_regularization",
    "visualize_svm",
    "visualize_svm_lift",
    "visualize_threshold",
    "visualize_tree",
]
