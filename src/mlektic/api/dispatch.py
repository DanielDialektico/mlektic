"""Model-aware discovery and unified entry point for Mlektic visualizations."""

from __future__ import annotations

from typing import Any

from .._internal.common import _get_final_estimator

_SKLEARN_VIEWS: dict[str, tuple[str, ...]] = {
    "LinearRegression": ("visualize_lr", "visualize_lr_descent", "explain_lr_prediction"),
    "Ridge": ("visualize_lr", "visualize_regularization", "visualize_lr_descent", "explain_lr_prediction"),
    "RidgeCV": ("visualize_lr", "visualize_regularization", "visualize_lr_descent", "explain_lr_prediction"),
    "Lasso": ("visualize_lr", "visualize_regularization", "explain_lr_prediction"),
    "LassoCV": ("visualize_lr", "visualize_regularization", "explain_lr_prediction"),
    "ElasticNet": ("visualize_lr", "visualize_regularization", "explain_lr_prediction"),
    "ElasticNetCV": ("visualize_lr", "visualize_regularization", "explain_lr_prediction"),
    "SGDRegressor": ("visualize_lr", "explain_lr_prediction"),
    "HuberRegressor": ("visualize_lr", "explain_lr_prediction"),
    "BayesianRidge": ("visualize_lr", "explain_lr_prediction"),
    "LogisticRegression": (
        "visualize_logistic",
        "visualize_threshold",
        "visualize_calibration",
        "explain_logistic_prediction",
    ),
    "SGDClassifier": ("visualize_logistic", "visualize_threshold", "visualize_calibration"),
    "Perceptron": ("visualize_perceptron", "visualize_threshold"),
    "DecisionTreeClassifier": ("visualize_tree", "visualize_threshold", "visualize_calibration"),
    "DecisionTreeRegressor": ("visualize_tree",),
    "RandomForestClassifier": ("visualize_tree", "visualize_boosting", "visualize_threshold", "visualize_calibration"),
    "RandomForestRegressor": ("visualize_tree", "visualize_boosting"),
    "GradientBoostingClassifier": ("visualize_boosting", "visualize_threshold", "visualize_calibration"),
    "GradientBoostingRegressor": ("visualize_boosting",),
    "AdaBoostClassifier": ("visualize_boosting", "visualize_threshold", "visualize_calibration"),
    "AdaBoostRegressor": ("visualize_boosting",),
    "KNeighborsClassifier": ("visualize_knn", "visualize_threshold", "visualize_calibration"),
    "SVC": ("visualize_svm", "visualize_svm_lift", "visualize_threshold", "visualize_calibration"),
    "LinearDiscriminantAnalysis": ("visualize_gaussian_classifier", "visualize_threshold", "visualize_calibration"),
    "QuadraticDiscriminantAnalysis": ("visualize_gaussian_classifier", "visualize_threshold", "visualize_calibration"),
    "GaussianNB": ("visualize_gaussian_classifier", "visualize_threshold", "visualize_calibration"),
    "KMeans": ("visualize_kmeans", "visualize_kmeans_selection"),
    "PCA": ("visualize_pca", "visualize_pca_reconstruction"),
    "GaussianMixture": ("visualize_gmm",),
    "DBSCAN": ("visualize_dbscan",),
    "AgglomerativeClustering": ("visualize_hierarchical",),
}

_NEURAL_VIEWS: tuple[str, ...] = (
    "visualize_nn_architecture",
    "visualize_nn_blocks",
    "visualize_nn_graph",
    "visualize_nn_training",
    "visualize_nn_weights",
    "visualize_nn_backpropagation",
    "visualize_nn_gradient_flow",
    "visualize_nn_decision",
    "visualize_nn_representation",
    "visualize_nn_loss_landscape",
    "visualize_nn_training_step",
    "visualize_nn_hyperparameters",
    "explain_nn_prediction",
    "mlektic.corpus.build_math_corpus",
)

_UNSUPERVISED_PRIMARY = frozenset({"KMeans", "PCA", "GaussianMixture", "DBSCAN", "AgglomerativeClustering"})


def _is_torch_module(model: Any) -> bool:
    """Detect ``torch.nn.Module`` instances without eagerly importing ``torch``."""
    return any(
        cls.__module__.startswith("torch.nn") and cls.__name__ == "Module"
        for cls in type(model).__mro__
    )


def suggest_views(model: Any) -> tuple[str, ...]:
    """Return the recommended Mlektic visualization function names for *model*.

    Works for Scikit-learn estimators, Pipelines ending in a supported estimator,
    and PyTorch ``torch.nn.Module`` instances (without importing ``torch``).

    Args:
        model: Fitted or unfitted Scikit-learn estimator, Pipeline, or
            ``torch.nn.Module``.

    Returns:
        Ordered tuple of public Mlektic function names suited to *model*.
    """
    if _is_torch_module(model):
        return _NEURAL_VIEWS
    final = _get_final_estimator(model)
    kind = type(final).__name__
    if kind in _SKLEARN_VIEWS:
        return _SKLEARN_VIEWS[kind]
    if hasattr(final, "predict_proba") and hasattr(final, "classes_"):
        return ("visualize_threshold", "visualize_calibration")
    if hasattr(final, "decision_function") and hasattr(final, "classes_"):
        return ("visualize_threshold",)
    return ()


def visualize(model: Any, X: Any = None, y: Any = None, **kwargs: Any) -> Any:
    """Dispatch *model* to its primary Mlektic visualization.

    This convenience entry point routes Scikit-learn linear, logistic,
    supervised, and unsupervised estimators (including Pipelines) and PyTorch
    ``torch.nn.Module`` instances to their primary visualizer while keeping
    every specialized ``visualize_*`` function directly available.

    Args:
        model: Scikit-learn estimator/Pipeline or ``torch.nn.Module``.
        X: Input features (or sample/batch for PyTorch modules).
        y: Target values or labels (omitted for unsupervised estimators and
            PyTorch modules).
        **kwargs: Additional keyword arguments forwarded to the target function.

    Returns:
        A Plotly figure produced by the matched visualizer.

    Raises:
        TypeError: If *model* is not recognized or required arguments are missing.
    """
    import mlektic

    if _is_torch_module(model):
        return mlektic.visualize_nn(model, X, **kwargs)

    views = suggest_views(model)
    if not views:
        kind = type(_get_final_estimator(model)).__name__
        raise TypeError(
            f"mlektic.visualize does not have a default view for {kind}. "
            "Use a specific visualize_* function or check supported estimators in the README."
        )
    primary = views[0]
    fn = getattr(mlektic, primary)
    kind = type(_get_final_estimator(model)).__name__
    if kind in _UNSUPERVISED_PRIMARY:
        if X is None:
            raise TypeError(f"{primary} requires X.")
        return fn(model, X, **kwargs)
    if X is None or y is None:
        raise TypeError(f"{primary} requires both X and y.")
    return fn(model, X, y, **kwargs)


__all__ = ["suggest_views", "visualize"]
