"""Mlektic public package exports."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version

from .api.lessons import (
    visualize_bias_variance,
    visualize_boosting,
    visualize_knn,
    visualize_regularization,
    visualize_svm,
    visualize_threshold,
    visualize_tree,
)
from .api.linear import visualize_lr_descent
from .api.neural import (
    TorchTrainingRecorder,
    build_nn_math_report,
    display_nn_math_report,
    explain_nn_prediction,
    export_nn_math_report,
    inspect_nn,
    register_neural_descriptor,
    visualize_nn,
    visualize_nn_architecture,
    visualize_nn_backpropagation,
    visualize_nn_blocks,
    visualize_nn_decision,
    visualize_nn_gradient_flow,
    visualize_nn_graph,
    visualize_nn_hyperparameters,
    visualize_nn_loss_landscape,
    visualize_nn_representation,
    visualize_nn_training,
    visualize_nn_training_step,
    visualize_nn_weights,
)
from .api.optimize import (
    export_figure,
    show_optimized,
)
from .api.unsupervised import (
    visualize_autoencoder,
    visualize_dbscan,
    visualize_gmm,
    visualize_hierarchical,
    visualize_kmeans,
    visualize_pca,
    visualize_tsne,
)
from .core import (
    build_lr_figure,
    build_multivar_lr_figure,
    build_plane_lr_figure,
    build_simple_lr_figure,
    explain_lr_prediction,
    fit_history,
    visualize_lr,
)
from .logistic import (
    build_binary_multivar_logistic_figure,
    build_binary_plane_logistic_figure,
    build_binary_simple_logistic_figure,
    build_logistic_figure,
    build_multiclass_1d_logistic_figure,
    build_multiclass_multivar_logistic_figure,
    explain_logistic_prediction,
    fit_history_logistic,
    visualize_logistic,
)
from .visualization.design import VisualSpec, VisualTokens, available_themes, get_theme_tokens

try:
    __version__ = _distribution_version("mlektic")
except PackageNotFoundError:  # pragma: no cover - source tree without installation
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "fit_history",
    "build_lr_figure",
    "build_simple_lr_figure",
    "build_plane_lr_figure",
    "build_multivar_lr_figure",
    "visualize_lr",
    "visualize_lr_descent",
    "visualize_regularization",
    "visualize_bias_variance",
    "visualize_threshold",
    "visualize_tree",
    "visualize_boosting",
    "visualize_knn",
    "visualize_svm",
    "visualize_kmeans",
    "visualize_pca",
    "visualize_gmm",
    "visualize_dbscan",
    "visualize_hierarchical",
    "visualize_tsne",
    "visualize_autoencoder",
    "explain_lr_prediction",
    "build_logistic_figure",
    "fit_history_logistic",
    "visualize_logistic",
    "build_binary_simple_logistic_figure",
    "build_binary_plane_logistic_figure",
    "build_binary_multivar_logistic_figure",
    "build_multiclass_1d_logistic_figure",
    "build_multiclass_multivar_logistic_figure",
    "explain_logistic_prediction",
    "show_optimized",
    "export_figure",
    "TorchTrainingRecorder",
    "build_nn_math_report",
    "display_nn_math_report",
    "visualize_nn",
    "visualize_nn_architecture",
    "visualize_nn_backpropagation",
    "visualize_nn_graph",
    "visualize_nn_training_step",
    "visualize_nn_representation",
    "visualize_nn_gradient_flow",
    "visualize_nn_decision",
    "visualize_nn_hyperparameters",
    "visualize_nn_loss_landscape",
    "visualize_nn_training",
    "visualize_nn_weights",
    "explain_nn_prediction",
    "export_nn_math_report",
    "inspect_nn",
    "register_neural_descriptor",
    "visualize_nn_blocks",
    "VisualSpec",
    "VisualTokens",
    "available_themes",
    "get_theme_tokens",
]
