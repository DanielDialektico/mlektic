"""Compact numeric payloads for animated Plotly figures.

Animated 2D surfaces dominate exported HTML size: every frame used to repeat
the constant ``x``/``y`` grids next to ``z`` as float64. Frames now carry only
``z``; Plotly's ``animate`` merges a frame into its trace, so the grids of the
base trace stay in place. ``surface_values`` stores the moving values at
display precision.
"""

from __future__ import annotations

import numpy as np
import plotly

_BINARY_ARRAYS = int(plotly.__version__.split(".", 1)[0]) >= 6


def surface_values(values) -> np.ndarray:
    """Values for a Plotly surface at display precision.

    Plotly 6 serializes NumPy arrays as base64 typed arrays, so float32 halves
    the payload. Plotly 5 writes JSON lists, where float32 would print long
    float64 expansions, so values are rounded to six decimals instead.
    """
    array = np.asarray(values, dtype=float)
    if _BINARY_ARRAYS:
        return array.astype(np.float32)
    return np.round(array, 6)


__all__ = ["surface_values"]
