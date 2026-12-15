"""Coordinate handling for lessons that replay fitted sklearn estimators."""

from itertools import chain, product

import numpy as np
from sklearn.pipeline import Pipeline

from .._internal.common import _get_final_estimator as final_estimator

__all__ = ["final_estimator", "model_matrix", "plane_inverse", "preprocessing", "restore_plane"]


def preprocessing(model):
    return model[:-1] if isinstance(model, Pipeline) and len(model) > 1 else None


def model_matrix(model, X):
    """Replay learning algorithms in the space where their distances were fitted."""
    prefix = preprocessing(model)
    values = X if prefix is None else prefix.transform(X.copy() if hasattr(X, "copy") else X)
    return np.asarray(values.toarray() if hasattr(values, "toarray") else values, dtype=float)


def plane_inverse(model, X, matrix):
    """Only map geometry back when the prefix actually recovers the input plane."""
    prefix = preprocessing(model)
    if prefix is None or not hasattr(prefix, "inverse_transform") or matrix.shape != np.shape(X):
        return None
    try:
        restored = prefix.inverse_transform(matrix.copy())
    except (ValueError, NotImplementedError):
        return None
    return prefix.inverse_transform if np.allclose(restored, X) else None


def restore_plane(fig, inverse):
    """Map the whole geometric panel together, including paths and cell boundaries.

    The second panel and replay statistics stay in fitted units. NaNs separate
    disconnected polygons and must never enter a sklearn transformer.
    """
    if inverse is None:
        return
    fig.layout.title.text = fig.layout.title.text.replace(
        "<br>", " <sup>(metrics in preprocessed space)</sup><br>", 1
    )
    axes = fig.layout.xaxis, fig.layout.yaxis
    corners = inverse(np.array(list(product(*(axis.range for axis in axes)))))
    for axis, values in zip(axes, corners.T):
        axis.range = [values.min(), values.max()]
    for trace in chain(fig.data, *(frame.data for frame in fig.frames)):
        if trace.xaxis not in (None, "x") or trace.x is None or trace.y is None:
            continue
        xy = np.column_stack((trace.x, trace.y)).astype(float)
        valid = np.isfinite(xy).all(axis=1)
        if valid.any():
            xy[valid] = inverse(xy[valid])
            trace.x, trace.y = xy.T
