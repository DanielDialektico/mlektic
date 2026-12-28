"""Keep raster figures intact under Plotly's own playback.

Contours and heatmaps cannot be interpolated.  When a frame updates
``scatter`` traces (which Plotly can interpolate), Plotly first runs a
transition that redraws every cartesian subplot with the frame's interpolable
traces only: a subplot's contours or heatmap, animated or static, disappear,
and the full redraw that follows is interrupted by the next frame.  During
playback the regions panel of a multiclass figure was blank, and so was the
level-curve panel of the gradient-descent lesson.
Mlektic's fluid controller avoids that path, but renderers that run no
scripts (JupyterLab, VS Code) play frames with Plotly itself.

:func:`draw_animated_scatter_as_shapes` moves the moving parts of such scatter
traces (the progress line and current-state markers of a loss panel) into
layout shapes, frame by frame: the frames then update only raster traces and
the layout, which Plotly redraws in one pass.  The traces stay in the figure,
without data, so legends keep their entries; their styling is copied to the
shapes exactly (colour, width, dash, opacity, marker size and outline).
"""

from __future__ import annotations

from typing import Any, Iterable

RASTER_TRACES = frozenset({"contour", "heatmap", "histogram2d", "histogram2dcontour", "image"})
META_KEY = "mlektic_raster_frames"


def _plain(value: Any) -> Any:
    if hasattr(value, "to_plotly_json"):
        value = value.to_plotly_json()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _merge(base: dict, update: dict) -> dict:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _values(values: Any) -> list:
    if values is None:
        return []
    if isinstance(values, dict) and "bdata" in values:
        # Typed arrays only appear on raster traces; scatter updates are lists.
        return []
    return list(values)


def _segments(xs: Iterable, ys: Iterable) -> list[list[tuple[float, float]]]:
    segments: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for x, y in zip(xs, ys):
        if x is None or y is None:
            if current:
                segments.append(current)
            current = []
            continue
        current.append((float(x), float(y)))
    if current:
        segments.append(current)
    return segments


_HIDDEN_PATH = "M0,0"


def _trace_geometry(trace: dict) -> tuple[list[list[tuple[float, float]]], list[tuple[float, float]]]:
    """The line segments and marker positions one scatter trace state draws."""
    if trace.get("visible") is False:
        return [], []
    segments = _segments(_values(trace.get("x")), _values(trace.get("y")))
    mode = trace.get("mode") or "lines+markers"
    lines = [segment for segment in segments if len(segment) >= 2] if "lines" in mode else []
    markers = [point for segment in segments for point in segment] if "markers" in mode else []
    return lines, markers


def _fmt_coord(value: float) -> str:
    return f"{value:.6g}"


def _trace_shapes(
    trace: dict,
    line_slots: int,
    marker_slots: int,
    *,
    omit_default_opacity: bool = False,
    omit_default_dash: bool = False,
) -> list[dict]:
    """Shapes for one trace state, in a fixed number of slots.

    Plotly merges a frame's shapes into the previous ones by position, so
    every slot keeps its kind and sets every attribute it needs when visible;
    unused slots emit a minimal hidden dict.
    """
    lines, markers = _trace_geometry(trace)
    xref = trace.get("xaxis") or "x"
    yref = trace.get("yaxis") or "y"
    opacity = trace.get("opacity")
    opacity = 1.0 if opacity is None else float(opacity)
    line = trace.get("line") or {}
    line_dash = line.get("dash", "solid")
    marker = trace.get("marker") or {}
    outline = marker.get("line") or {}
    radius = float(marker.get("size", 6)) / 2.0
    shapes: list[dict] = []
    for slot in range(line_slots):
        segment = lines[slot] if slot < len(lines) else None
        if segment is None:
            shapes.append({"type": "path", "visible": False})
            continue
        line_style: dict[str, Any] = {"color": line.get("color"), "width": line.get("width", 2)}
        if not (omit_default_dash and line_dash == "solid"):
            line_style["dash"] = line_dash
        shape: dict[str, Any] = {
            "type": "path",
            "visible": True,
            "path": "M" + "L".join(f"{_fmt_coord(x)},{_fmt_coord(y)}" for x, y in segment),
            "xref": xref,
            "yref": yref,
            "line": line_style,
        }
        if not (omit_default_opacity and opacity == 1.0):
            shape["opacity"] = opacity
        shapes.append(shape)
    colors = marker.get("color")
    symbol = marker.get("symbol")
    hollow = isinstance(symbol, str) and symbol.endswith("-open")
    for slot in range(marker_slots):
        point = markers[slot] if slot < len(markers) else None
        if point is None:
            shapes.append({"type": "circle", "visible": False})
            continue
        x, y = point
        # A per-point colour list colours each circle; an open symbol is an outline only.
        fill = colors[slot % len(colors)] if isinstance(colors, (list, tuple)) and colors else colors
        circle: dict[str, Any] = {
            "type": "circle",
            "visible": True,
            "xref": xref,
            "yref": yref,
            "xsizemode": "pixel",
            "ysizemode": "pixel",
            "xanchor": x,
            "yanchor": y,
            "x0": -radius,
            "x1": radius,
            "y0": -radius,
            "y1": radius,
            "fillcolor": "rgba(0,0,0,0)" if hollow else fill,
            "line": {
                "color": fill if hollow else outline.get("color", fill),
                "width": outline.get("width", 1.5 if hollow else 0),
            },
        }
        if not (omit_default_opacity and opacity == 1.0):
            circle["opacity"] = opacity
        shapes.append(circle)
    return shapes


def _log_axis(fig: Any, ref: str) -> bool:
    name = ref[0] + "axis" + ref[1:]
    axis = getattr(fig.layout, name, None)
    return axis is not None and axis.type == "log"


def draw_animated_scatter_as_shapes(fig: Any) -> dict | None:
    """Draw frame-updated scatter traces as layout shapes in figures that draw rasters.

    Returns what was converted (also stored in ``layout.meta``), or ``None``
    when the figure needs no change.
    """
    frames = list(fig.frames or ())
    if not frames:
        return None
    data = list(fig.data)
    has_raster = any(trace.type in RASTER_TRACES for trace in data)
    animated_scatter: set[int] = set()
    for frame in frames:
        indices = list(frame.traces) if frame.traces is not None else list(range(len(frame.data or ())))
        for index in indices:
            if index >= len(data):
                continue
            if data[index].type == "scatter":
                animated_scatter.add(index)
    if not has_raster or not animated_scatter:
        return None
    converted = sorted(
        index
        for index in animated_scatter
        if not _log_axis(fig, data[index].xaxis or "x") and not _log_axis(fig, data[index].yaxis or "y")
    )
    if not converted:
        return None

    base_traces = {index: _plain(data[index]) for index in converted}
    base_shapes = [_plain(shape) for shape in fig.layout.shapes or ()]

    frame_states: list[dict[int, dict]] = []
    for frame in frames:
        indices = list(frame.traces) if frame.traces is not None else list(range(len(frame.data or ())))
        states = dict(base_traces)
        for position, index in enumerate(indices):
            if index in base_traces:
                states[index] = _merge(base_traces[index], _plain(frame.data[position]))
        frame_states.append(states)
    slots: dict[int, tuple[int, int]] = {}
    shape_flags: dict[int, tuple[bool, bool]] = {}
    all_states = [base_traces, *frame_states]
    for index in converted:
        geometries = [_trace_geometry(states[index]) for states in all_states]
        slots[index] = (max(len(lines) for lines, _ in geometries), max(len(points) for _, points in geometries))
        omit_opacity = all((states[index].get("opacity") in (None, 1, 1.0)) for states in all_states)
        omit_dash = all(((states[index].get("line") or {}).get("dash") in (None, "solid")) for states in all_states)
        shape_flags[index] = (omit_opacity, omit_dash)

    def shapes_for(states: dict[int, dict]) -> list[dict]:
        shapes: list[dict] = []
        for index in converted:
            omit_opacity, omit_dash = shape_flags[index]
            shapes.extend(
                _trace_shapes(
                    states[index],
                    *slots[index],
                    omit_default_opacity=omit_opacity,
                    omit_default_dash=omit_dash,
                )
            )
        return shapes

    for frame, states in zip(frames, frame_states):
        indices = list(frame.traces) if frame.traces is not None else list(range(len(frame.data or ())))
        kept_data, kept_indices = [], []
        for position, index in enumerate(indices):
            if index not in base_traces:
                kept_data.append(frame.data[position])
                kept_indices.append(index)
        layout = _plain(frame.layout) if frame.layout is not None else {}
        own_shapes = layout.get("shapes")
        frame_shapes = list(own_shapes) if own_shapes is not None else list(base_shapes)
        layout["shapes"] = frame_shapes + shapes_for(states)
        frame.data = kept_data
        frame.traces = kept_indices
        frame.layout = layout

    fig.layout.shapes = base_shapes + shapes_for(base_traces)
    for index in converted:
        # One undefined point draws nothing but keeps the legend entry.
        fig.data[index].x = [None]
        fig.data[index].y = [None]
        fig.data[index].hoverinfo = "skip"

    record = {
        "converted_traces": converted,
        "reason": (
            "the figure draws raster traces; Plotly's transition would redraw their subplot "
            "without them, so the moving scatter parts are layout shapes"
        ),
    }
    meta = dict(fig.layout.meta or {}) if isinstance(fig.layout.meta, dict) else {}
    meta[META_KEY] = record
    fig.layout.meta = meta
    return record


__all__ = ["META_KEY", "RASTER_TRACES", "draw_animated_scatter_as_shapes"]
