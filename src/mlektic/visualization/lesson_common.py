"""Shared pieces of the lesson figures: inputs, colours, geometry, two-panel layout."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import plotly.graph_objects as go

from .neural.geometry import CLASS_COLORS
from .theme import create_annotation, get_base_layout, get_legend_props, get_sliders, get_updatemenus

# The two-panel layout: the data plane on the left, one curve over the steps on the right.
LEFT_DOMAIN = (0.0, 0.45)
RIGHT_DOMAIN = (0.68, 1.0)
# The legend sits in the gap between the panels, where it covers no mark.
LEGEND_X = 0.462
PLOT_TOP = 0.86
ANNOTATION_ROWS = (1.27, 1.17, 1.07)
UNASSIGNED_COLOR = "rgba(150,150,150,0.55)"


def frame_updates(traces):
    """Keep fixed grid coordinates, hover templates and styling on base traces."""
    updates = []
    for trace in traces:
        if trace.type in ("heatmap", "contour"):
            updates.append(type(trace)(z=trace.z))
        elif trace.uid in ("MODEL_LINE", "BOOST_RESIDUALS"):
            updates.append(go.Scatter(y=trace.y))
        else:
            updates.append(go.Scatter(x=trace.x, y=trace.y))
    return updates


def two_features(X: Any, function: str) -> tuple[np.ndarray, list[str]]:
    """The input as an ``(n, 2)`` float matrix, with display names for its columns."""
    names = [str(column) for column in X.columns] if hasattr(X, "columns") else None
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != 2:
        raise ValueError(
            f"{function} draws the input plane, so X must have exactly two columns; "
            "project wider data first (for example with PCA) and fit on the projection."
        )
    if matrix.shape[0] < 3:
        raise ValueError(f"{function} needs at least three rows.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("X must contain only finite values.")
    return matrix, names if names is not None else ["x₁", "x₂"]


def color(index: int) -> str:
    """The discrete colour of cluster or component ``index``."""
    return CLASS_COLORS[int(index) % len(CLASS_COLORS)]


def rgba(hex_color: str, alpha: float) -> str:
    """``#rrggbb`` with an alpha channel."""
    value = hex_color.lstrip("#")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red},{green},{blue},{alpha})"


def padded_box(X: np.ndarray, pad: float = 0.08) -> tuple[list[float], list[float]]:
    """Axis ranges holding every point with a margin."""
    ranges = []
    for column in X.T:
        lo, hi = float(column.min()), float(column.max())
        width = max(hi - lo, 1e-9)
        ranges.append([lo - pad * width, hi + pad * width])
    return ranges[0], ranges[1]


def clip_half_plane(polygon: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Keep the part of a convex polygon where ``normal · p <= offset`` (Sutherland–Hodgman)."""
    if len(polygon) == 0:
        return polygon
    kept = []
    for i, current in enumerate(polygon):
        following = polygon[(i + 1) % len(polygon)]
        inside_now = normal @ current <= offset
        inside_next = normal @ following <= offset
        if inside_now:
            kept.append(current)
        if inside_now != inside_next:
            t = (offset - normal @ current) / (normal @ (following - current))
            kept.append(current + t * (following - current))
    return np.asarray(kept)


def voronoi_cells(centres: np.ndarray, box: tuple[Sequence[float], Sequence[float]]) -> list[np.ndarray]:
    """The region of the box nearest to each centre, as a convex polygon."""
    (x0, x1), (y0, y1) = box
    rectangle = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    cells = []
    for k, centre in enumerate(centres):
        cell = rectangle
        for j, other in enumerate(centres):
            if j == k or np.allclose(other, centre):
                continue
            # ‖p − μk‖² ≤ ‖p − μj‖²  ⇔  2(μj − μk)·p ≤ ‖μj‖² − ‖μk‖²
            cell = clip_half_plane(cell, 2.0 * (other - centre), float(other @ other - centre @ centre))
        cells.append(cell)
    return cells


def closed(polygon: np.ndarray) -> tuple[list, list]:
    """The polygon's x and y lists, back to the first vertex."""
    if len(polygon) == 0:
        return [None], [None]
    ring = np.vstack([polygon, polygon[:1]])
    return ring[:, 0].tolist(), ring[:, 1].tolist()


def ellipse(mean: np.ndarray, covariance: np.ndarray, radius: float, points: int = 72) -> np.ndarray:
    """Points at Mahalanobis distance ``radius`` from ``mean``."""
    values, vectors = np.linalg.eigh(covariance)
    angle = np.linspace(0.0, 2.0 * np.pi, points)
    circle = np.column_stack([np.cos(angle), np.sin(angle)])
    return mean + radius * circle * np.sqrt(np.maximum(values, 0.0)) @ vectors.T


def fmt(value: float, dec: int) -> str:
    """Fixed decimals without a negative zero."""
    text = f"{value:.{dec}f}"
    return "0." + "0" * dec if text == "-0." + "0" * dec else text


def finish_layout(
    fig: go.Figure,
    *,
    title: str,
    subtitle: str,
    annotations: list[str],
    frame_names: list[str],
    slider_labels: list[str],
    slider_prefix: str,
    frame_duration: int,
    feature_names: list[str],
    left_ranges: tuple[list[float], list[float]],
    right_axes: dict[str, Any],
    equal_scale: bool = True,
    theme: str | None = None,
) -> None:
    """Two panels, three equation rows, slider and buttons, as in the classic figures."""
    sliders = get_sliders(len(frame_names), theme=theme)
    for step, name, label in zip(sliders[0]["steps"], frame_names, slider_labels):
        step["args"][0] = [name]
        step["label"] = label
    sliders[0]["currentvalue"]["prefix"] = slider_prefix
    layout = get_base_layout(
        f"{title}<br><span style='font-size:12px'>{subtitle}</span>", margin_t=190, theme=theme
    )
    fig.update_layout(
        **layout,
        annotations=annotation_rows(annotations, theme=theme),
        sliders=sliders,
        updatemenus=get_updatemenus(frame_duration, theme=theme),
        legend={**get_legend_props(theme=theme), "x": LEGEND_X, "y": PLOT_TOP, "xanchor": "left",
                "yanchor": "top", "font": {"size": 11}},
        xaxis=dict(domain=list(LEFT_DOMAIN), title=feature_names[0], range=left_ranges[0],
                   **({"constrain": "domain"} if equal_scale else {})),
        yaxis=dict(
            domain=[0.0, PLOT_TOP],
            title=feature_names[1],
            range=left_ranges[1],
            **({"scaleanchor": "x", "scaleratio": 1, "constrain": "domain"} if equal_scale else {}),
        ),
        xaxis2=dict(domain=list(RIGHT_DOMAIN), anchor="y2", **right_axes.get("x", {})),
        yaxis2=dict(domain=[0.0, PLOT_TOP], anchor="x2", **right_axes.get("y", {})),
    )


def annotation_rows(texts: list[str], *, theme: str | None = None) -> list[dict]:
    """The three equation rows above the panels."""
    return [create_annotation(text, y=y, theme=theme) for text, y in zip(texts, ANNOTATION_ROWS)]


def record(fig: go.Figure, key: str, payload: dict[str, Any]) -> None:
    """Store a lesson's record under ``layout.meta[key]``."""
    meta = dict(fig.layout.meta or {}) if isinstance(fig.layout.meta, dict) else {}
    meta[key] = payload
    fig.update_layout(meta=meta)


def match_centres(found: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, float]:
    """The permutation of ``reference`` closest to ``found``, and the largest distance left."""
    from scipy.optimize import linear_sum_assignment

    cost = np.linalg.norm(found[:, None, :] - reference[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    order = np.empty(len(found), dtype=int)
    order[rows] = cols
    return order, float(cost[rows, cols].max())


__all__ = [
    "UNASSIGNED_COLOR",
    "annotation_rows",
    "clip_half_plane",
    "closed",
    "color",
    "ellipse",
    "finish_layout",
    "fmt",
    "match_centres",
    "padded_box",
    "record",
    "rgba",
    "two_features",
    "voronoi_cells",
]
