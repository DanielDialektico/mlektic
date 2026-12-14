"""Training and parameter-mathematics Plotly builders for neural networks."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ...neural.introspection import describe_torch_model
from ...neural.taxonomy import select_with_ellipsis, shape_tex
from ._style import NEURAL_COLORS, animation_button_style, neural_layout
from .math_format import matrix_latex, parameter_snapshot, vector_latex


def _history_array(history: Dict[str, Any], key: str) -> np.ndarray:
    values = np.asarray(history.get(key, []), dtype=float)
    if values.size == 0:
        raise ValueError(f"History does not contain '{key}'.")
    return values


def _frame_indices(frame_count: int, max_frames: int | None) -> np.ndarray:
    if max_frames is None or frame_count <= max_frames:
        return np.arange(frame_count, dtype=int)
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1 or None.")
    return np.unique(np.linspace(0, frame_count - 1, max_frames, dtype=int))


def _animation_controls(
    steps: np.ndarray,
    frame_duration: int,
    *,
    frame_names: Sequence[str] | None = None,
) -> Tuple[list, list]:
    names = list(frame_names) if frame_names is not None else [str(index) for index in range(steps.size)]
    controls = [
        {
            "type": "buttons",
            "direction": "left",
            "x": 0.0,
            "y": 1.08,
            "xanchor": "left",
            **animation_button_style(),
            "buttons": [
                {
                    "label": "Play",
                    "method": "animate",
                    "args": [None, {"frame": {"duration": frame_duration, "redraw": True}, "fromcurrent": True}],
                },
                {
                    "label": "Pause",
                    "method": "animate",
                    "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}}],
                },
            ],
        }
    ]
    slider_steps = [
        {
            "label": str(step),
            "method": "animate",
            "args": [[name], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}],
        }
        for step, name in zip(steps, names)
    ]
    sliders = [{"active": 0, "currentvalue": {"prefix": "Step: "}, "pad": {"t": 45}, "steps": slider_steps}]
    return controls, sliders


def _stable_range(values: Sequence[np.ndarray], padding: float = 0.08) -> list[float] | None:
    finite = [np.asarray(value, dtype=float).ravel() for value in values if np.asarray(value).size]
    combined = np.concatenate(finite) if finite else np.array([])
    combined = combined[np.isfinite(combined)]
    if not combined.size:
        return None
    low, high = float(combined.min()), float(combined.max())
    span = high - low
    if span <= 1e-9 * max(abs(low), abs(high), 1e-12):
        # A constant metric: a readable band around it instead of ticks like 0.5000000005.
        span = 0.1 * max(abs(low), abs(high)) or 1.0
    return [low - padding * span, high + padding * span]



_METRIC_LABELS = {
    "mse": "MSE",
    "mae": "MAE",
    "r2": "R²",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
}


def _metric_label(name: str) -> str:
    """Display name of a recorded metric: acronyms upper-case, R² with its square."""
    key = str(name).lower()
    return _METRIC_LABELS.get(key, str(name).replace("_", " ").capitalize())


_DECIMALS = 4


def _metric_annotation(step: int, loss: float, metrics: Sequence[tuple[str, float]]) -> Dict[str, Any]:
    # One precision for every value in the line: the loss and the metrics alike.
    parts = [rf"t={step}", rf"\mathcal{{L}}={loss:.{_DECIMALS}f}"]
    parts.extend(rf"\mathrm{{{name}}}={value:.{_DECIMALS}f}" for name, value in metrics if np.isfinite(value))
    return {
        "x": 0.99,
        "y": 1.15,
        "xref": "paper",
        "yref": "paper",
        "text": "$" + r"\quad".join(parts) + "$",
        "showarrow": False,
        "xanchor": "right",
        "font": {"size": 13, "color": NEURAL_COLORS["text"]},
    }


def build_nn_training_figure(
    history: Dict[str, Any],
    *,
    title: str | None = None,
    frame_duration: int = 120,
    max_metrics: int = 3,
    max_frames: int | None = 30,
) -> go.Figure:
    """Animate loss and three performance metrics in a compact 2-by-2 grid."""
    steps = _history_array(history, "steps").astype(int)
    loss = np.asarray(history.get("loss", np.full(steps.size, np.nan)), dtype=float)
    metrics = [
        (name, np.asarray(values, dtype=float))
        for name, values in history.get("metrics", {}).items()
        if np.asarray(values).size
    ][:max_metrics]
    if not np.isfinite(loss).any() and not metrics:
        raise ValueError("History needs a loss or at least one performance metric.")
    metric_titles = [_metric_label(name) for name, _ in metrics]
    metric_titles.extend(["Metric not recorded"] * (3 - len(metric_titles)))
    subplot_titles = [r"$\text{Recorded loss: }\mathcal{L}_t$", *metric_titles]
    figure = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes="all",
        subplot_titles=subplot_titles,
        horizontal_spacing=0.10,
        vertical_spacing=0.16,
    )
    figure.add_trace(
        go.Scatter(
            x=steps,
            y=loss,
            mode="lines",
            line={"color": NEURAL_COLORS["output"], "width": 1.5},
            opacity=0.20,
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=steps[:1],
            y=loss[:1],
            mode="lines+markers",
            name=r"$\mathcal{L}$",
            line={"color": NEURAL_COLORS["output"], "width": 3},
            marker={"size": 6},
            hovertemplate="step=%{x}<br>loss=%{y:.6f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    palette = [
        NEURAL_COLORS["linear"],
        NEURAL_COLORS["input"],
        NEURAL_COLORS["activation"],
        NEURAL_COLORS["regularization"],
        NEURAL_COLORS["output"],
    ]
    metric_positions = [(1, 2), (2, 1), (2, 2)]
    missing_annotations = []
    for metric_row, metric_column in metric_positions[len(metrics) :]:
        missing_annotations.append(
            {
                "x": 0.225 if metric_column == 1 else 0.775,
                "y": 0.79 if metric_row == 1 else 0.21,
                "xref": "paper",
                "yref": "paper",
                "text": "Pass predictions and targets to recorder.record()",
                "showarrow": False,
                "font": {"size": 12, "color": NEURAL_COLORS["muted"]},
            }
        )
    subplot_annotations = [*list(figure.layout.annotations), *missing_annotations]
    for index, ((name, values), (metric_row, metric_column)) in enumerate(
        zip(metrics, metric_positions)
    ):
        figure.add_trace(
            go.Scatter(
                x=steps,
                y=values,
                mode="lines",
                line={"color": palette[index % len(palette)], "width": 1.5},
                opacity=0.20,
                hoverinfo="skip",
                showlegend=False,
            ),
            row=metric_row,
            col=metric_column,
        )
        figure.add_trace(
            go.Scatter(
                x=steps[:1],
                y=values[:1],
                mode="lines+markers",
                name=name,
                line={"color": palette[index % len(palette)], "width": 2.5},
                marker={"size": 5},
                hovertemplate=f"step=%{{x}}<br>{name}=%{{y:.5f}}<extra></extra>",
                showlegend=False,
            ),
            row=metric_row,
            col=metric_column,
        )
    dynamic_trace_indices = [1, *[3 + 2 * index for index in range(len(metrics))]]
    selected_frames = _frame_indices(steps.size, max_frames)
    frames = []
    for frame_index in selected_frames:
        frame_data = [go.Scatter(x=steps[: frame_index + 1], y=loss[: frame_index + 1])]
        frame_data.extend(
            go.Scatter(x=steps[: frame_index + 1], y=values[: frame_index + 1]) for _, values in metrics
        )
        current_metrics = [
            (name, float(values[frame_index])) for name, values in metrics if frame_index < values.size
        ]
        frames.append(
            go.Frame(
                name=str(int(frame_index)),
                data=frame_data,
                traces=dynamic_trace_indices,
                layout=go.Layout(
                    annotations=[
                        *subplot_annotations,
                        _metric_annotation(int(steps[frame_index]), float(loss[frame_index]), current_metrics),
                    ]
                ),
            )
        )
    figure.frames = frames
    controls, sliders = _animation_controls(
        steps[selected_frames],
        frame_duration,
        frame_names=[str(int(index)) for index in selected_frames],
    )
    if title is None:
        title = "Learning performance"
    layout = neural_layout(title, height=720)
    layout["title"]["x"] = 0.16
    layout["margin"] = {"t": 145, "r": 40, "b": 100, "l": 70}
    first_metrics = [(name, float(values[0])) for name, values in metrics]
    figure.update_layout(
        **layout,
        updatemenus=controls,
        sliders=sliders,
        annotations=[
            *subplot_annotations,
            _metric_annotation(int(steps[0]), float(loss[0]), first_metrics),
        ],
        showlegend=False,
        meta={
            "mlektic_neural_history": {
                "history_schema_version": history.get("history_schema_version", 1),
                "recorded_steps": int(steps.size),
                "training_config": dict(history.get("training_config", {})),
                "frame_semantics": list(history.get("frame_semantics", [])),
                "optimizer_groups": list(history.get("optimizer_groups", [])),
                "captured": {
                    "parameters": bool(history.get("parameters")),
                    "buffers": bool(history.get("buffers")),
                    "gradients": bool(history.get("gradients")),
                    "activations": bool(history.get("activations")),
                    "optimizer_state_norms": bool(history.get("optimizer_state_norms")),
                },
            }
        },
    )
    for row in (1, 2):
        for column in (1, 2):
            figure.update_xaxes(gridcolor=NEURAL_COLORS["grid"], row=row, col=column)
    figure.update_xaxes(title_text="Training step", row=2, col=1)
    figure.update_xaxes(title_text="Training step", row=2, col=2)
    if steps.size > 1:
        figure.update_xaxes(range=[float(steps[0]), float(steps[-1])])
        if steps[-1] - steps[0] <= 12:
            # Few recorded steps: integer ticks only (no "1.5" training steps).
            figure.update_xaxes(dtick=1)
    figure.update_yaxes(title_text=r"$\mathcal{L}$", gridcolor=NEURAL_COLORS["grid"], row=1, col=1)
    loss_range = _stable_range([loss])
    if loss_range:
        figure.update_yaxes(range=loss_range, row=1, col=1)
    for (name, values), (metric_row, metric_column) in zip(metrics, metric_positions):
        figure.update_yaxes(
            title_text=_metric_label(name),
            gridcolor=NEURAL_COLORS["grid"],
            row=metric_row,
            col=metric_column,
        )
        metric_range = _stable_range([values])
        if metric_range:
            figure.update_yaxes(range=metric_range, row=metric_row, col=metric_column)
    return figure


def _parameter_symbol(name: str, array: np.ndarray, index: int) -> str:
    """Course notation: Theta for weight matrices, bold theta_0 for biases.

    A one-dimensional ``weight`` belongs to a normalization layer: it scales
    each channel (gamma), so it is not written as a weight matrix.
    """
    if name.endswith(".weight"):
        if array.ndim == 1:
            return rf"\boldsymbol{{\gamma}}^{{({index})}}_t"
        base = r"\Theta" if array.ndim == 2 else "K"
        return rf"{base}^{{({index})}}_t"
    if name.endswith(".bias"):
        return rf"\boldsymbol{{\theta}}^{{({index})}}_{{0,t}}"
    return rf"\theta^{{({index})}}_{{\mathrm{{{name.replace('.', '_')}}},t}}"


def _weight_annotations(
    history: Dict[str, Any],
    frame_index: int,
    selected_names: Sequence[str | None],
    step: int,
    dec: int,
    max_rows: int,
    max_cols: int,
    omitted_count: int,
) -> List[Dict[str, Any]]:
    snapshot = parameter_snapshot(history, frame_index)
    annotations: List[Dict[str, Any]] = [
        {
            "x": 0.5,
            "y": 0.98,
            "xref": "paper",
            "yref": "paper",
            "text": (
                r"$\mathbf{z}^{(\ell)}_t=\Theta^{(\ell)}_t\mathbf{a}^{(\ell-1)}_t+\boldsymbol{\theta}^{(\ell)}_{0,t},\quad "
                r"\Theta^{(\ell)}_t\in\mathbb{R}^{d_\ell\times d_{\ell-1}},\quad "
                r"\boldsymbol{\theta}^{(\ell)}_{0,t}\in\mathbb{R}^{d_\ell}$"
            ),
            "showarrow": False,
            "font": {"size": 17, "color": NEURAL_COLORS["text"]},
        },
        {
            "x": 0.5,
            "y": 0.88,
            "xref": "paper",
            "yref": "paper",
            "text": rf"$t={step}\quad\text{{Each row of }}\Theta^{{(\ell)}}\text{{ produces one output pre-activation }}z_j^{{(\ell)}}.$",
            "showarrow": False,
            "font": {"size": 13, "color": NEURAL_COLORS["muted"]},
        },
    ]
    matrix_count = 0
    visual_heights = []
    for name in selected_names:
        if name is None:
            # The omission disclosure owns a matrix-sized corridor. A plain
            # text-height placeholder lets the following MathJax matrix extend
            # upward through the notice even when their anchors differ.
            visual_heights.append(5.00)
            continue
        array = snapshot.get(name)
        if array is not None and array.ndim >= 2:
            matrix_count += 1
            displayed_rows = min(int(array.shape[0]), max_rows)
            ellipsis_row = int(array.shape[0]) > max_rows
            visual_heights.append(0.70 + 1.25 * (displayed_rows + int(ellipsis_row)))
        else:
            visual_heights.append(1.20)
    # MathJax matrices extend above and below their annotation anchors. Reserve
    # a full visual row between tensors, including an omitted-row marker.
    gap = 3.2 if matrix_count > 2 else 2.0
    total_height = sum(visual_heights) + gap * max(len(visual_heights) - 1, 0)
    available_span = 0.70
    scale = available_span / max(total_height, 1e-12)
    y_positions = []
    cursor = 0.84
    for visual_height in visual_heights:
        item_height = visual_height * scale
        y_positions.append(cursor - item_height / 2.0)
        cursor -= item_height + gap * scale
    # MathJax's visible matrix box is not perfectly symmetric around Plotly's
    # annotation anchor: tall matrices extend farther below it.  Lift a
    # multi-row weight matrix when its matching bias vector follows so the
    # rendered pair keeps a clear visual gap without moving the vector or
    # compressing the remaining parameter list.
    for index, name in enumerate(selected_names[:-1]):
        if name is None or not name.endswith(".weight"):
            continue
        matching_bias = f"{name.removesuffix('.weight')}.bias"
        if selected_names[index + 1] != matching_bias:
            continue
        array = snapshot.get(name)
        if array is None or array.ndim < 2:
            continue
        displayed_rows = min(int(array.shape[0]), max_rows)
        has_ellipsis_row = int(array.shape[0]) > max_rows
        visible_rows = displayed_rows + int(has_ellipsis_row)
        if visible_rows <= 1:
            continue
        anchor_lift = min(0.095, 0.02375 * (visible_rows - 1))
        upper_bound = 0.82 if index == 0 else y_positions[index - 1] - 0.08
        y_positions[index] = max(
            y_positions[index],
            min(y_positions[index] + anchor_lift, upper_bound),
        )
    # A subsequent matrix can be lifted toward its bias after the general row
    # allocation. Preserve the omission row by translating that matrix and all
    # following tensors together, rather than sacrificing either clearance.
    omission_matrix_clearance = 0.14
    minimum_bottom_anchor = 0.05
    for index, name in enumerate(selected_names[:-1]):
        if name is not None:
            continue
        shortfall = omission_matrix_clearance - (y_positions[index] - y_positions[index + 1])
        if shortfall <= 0:
            continue
        shift = min(shortfall, max(0.0, y_positions[-1] - minimum_bottom_anchor))
        for following in range(index + 1, len(y_positions)):
            y_positions[following] -= shift
    layer_number = 0
    for y_position, name in zip(y_positions, selected_names):
        if name is None:
            annotations.append(
                {
                    "x": 0.5,
                    "y": y_position,
                    "xref": "paper",
                    "yref": "paper",
                    "text": (
                        f"<b>{omitted_count} intermediate parameter tensor"
                        f"{'s' if omitted_count != 1 else ''} omitted from this bounded view</b>"
                    ),
                    "showarrow": False,
                    "font": {"size": 12, "color": NEURAL_COLORS["muted"]},
                }
            )
            continue
        if name not in snapshot:
            continue
        array = snapshot[name]
        if name.endswith(".weight"):
            layer_number += 1
        effective_layer = max(layer_number, 1)
        symbol = _parameter_symbol(name, array, effective_layer)
        dimensions = shape_tex(array.shape, drop_batch=False)
        matrix = matrix_latex(array, dec=dec, max_rows=max_rows, max_cols=max_cols)
        role = (
            # A kernel tensor is shown flattened to one row per output channel.
            r"\text{rows }\leftrightarrow\text{ output channels; columns }\leftrightarrow"
            r"\text{ flattened kernel entries}"
            if array.ndim > 2
            else r"\text{rows }\leftrightarrow\text{ output units; columns }\leftrightarrow\text{ input coordinates}"
            if array.ndim == 2
            else r"\text{one multiplicative scale per channel}"
            if name.endswith(".weight")
            else r"\text{one additive offset per output unit}"
        )
        annotations.append(
            {
                "x": 0.5,
                "y": y_position,
                "xref": "paper",
                "yref": "paper",
                "text": rf"${symbol}={matrix}\in\mathbb{{R}}^{{{dimensions}}}\quad {role}$",
                "showarrow": False,
                "font": {"size": 14, "color": NEURAL_COLORS["text"]},
            }
        )
    return annotations


def build_nn_weight_figure(
    history: Dict[str, Any],
    *,
    parameter: str | None = None,
    title: str | None = None,
    frame_duration: int = 150,
    max_rows: int = 4,
    max_cols: int = 5,
    max_parameters: int = 6,
    max_frames: int | None = 30,
) -> go.Figure:
    """Animate parameter tensors entirely as mathematical LaTeX definitions."""
    parameters = history.get("parameters", {})
    available = [name for name, values in parameters.items() if values]
    if parameter is not None:
        if parameter not in parameters or not parameters[parameter]:
            raise ValueError(f"Parameter '{parameter}' was not captured by the recorder.")
        available = [parameter]
    if not available:
        raise ValueError("No parameter tensors were captured. Increase max_tensor_elements if needed.")
    selected_names = select_with_ellipsis(available, max_parameters)
    omitted_count = max(0, len(available) - sum(name is not None for name in selected_names))
    steps = _history_array(history, "steps").astype(int)
    frame_count = min(steps.size, min(len(parameters[name]) for name in available))
    steps = steps[:frame_count]
    selected_frames = _frame_indices(frame_count, max_frames)
    figure = go.Figure(go.Scatter(x=[], y=[], hoverinfo="skip", showlegend=False))
    frame_names = [str(int(index)) for index in selected_frames]
    figure.frames = [
        go.Frame(
            name=str(frame_index),
            data=[go.Scatter(x=[], y=[])],
            traces=[0],
            layout=go.Layout(
                annotations=_weight_annotations(
                    history,
                    frame_index,
                    selected_names,
                    int(steps[frame_index]),
                    3,
                    max_rows,
                    max_cols,
                    omitted_count,
                )
            ),
        )
        for frame_index in selected_frames
    ]
    controls, sliders = _animation_controls(
        steps[selected_frames],
        frame_duration,
        frame_names=frame_names,
    )
    if title is None:
        title = "Parameter evolution in mathematical notation"
    matrix_rows = sum(
        min(int(np.asarray(parameters[name][0]).shape[0]), max_rows)
        for name in selected_names
        if name is not None and np.asarray(parameters[name][0]).ndim >= 2
    )
    layout = neural_layout(
        title,
        height=max(650, 250 + 72 * len(selected_names) + 30 * matrix_rows),
    )
    layout["title"]["x"] = 0.5
    layout["title"]["xanchor"] = "center"
    layout["margin"] = {"t": 150, "r": 35, "b": 95, "l": 35}
    layout["meta"] = {
        "mlektic_neural_weights": {
            "omission_notice_layout": "reserved-matrix-height-row",
            "omission_notice_visual_height": 5.0,
            "omission_to_matrix_target_clearance": 0.14,
            "omitted_parameter_count": omitted_count,
        }
    }
    figure.update_layout(
        **layout,
        annotations=_weight_annotations(
            history,
            0,
            selected_names,
            int(steps[0]),
            3,
            max_rows,
            max_cols,
            omitted_count,
        ),
        updatemenus=controls,
        sliders=sliders,
        showlegend=False,
    )
    figure.update_xaxes(visible=False, range=[0, 1])
    figure.update_yaxes(visible=False, range=[0, 1])
    return figure


def _activation_annotations(
    layers: Sequence[Dict[str, Any]],
    history: Dict[str, Any],
    frame_index: int,
    step: int,
) -> List[Dict[str, Any]]:
    selected = select_with_ellipsis(layers, 6)
    annotations: List[Dict[str, Any]] = [
        {
            "x": 0.5,
            "y": 1.07,
            "xref": "paper",
            "yref": "paper",
            "text": rf"$t={step}\quad\mathbf{{a}}^{{(\ell)}}=\phi_\ell(\mathbf{{z}}^{{(\ell)}})$",
            "showarrow": False,
            "font": {"size": 17, "color": NEURAL_COLORS["text"]},
        }
    ]
    y_positions = np.linspace(0.88, 0.15, max(len(selected), 1))
    for y_position, layer in zip(y_positions, selected):
        if layer is None:
            text = r"$\vdots$"
        else:
            stats = history["activations"][layer["name"]]
            mean = float(stats["mean"][frame_index])
            std = float(stats["std"][frame_index])
            minimum = float(stats["min"][frame_index])
            maximum = float(stats["max"][frame_index])
            vector_values = history.get("activation_vectors", {}).get(layer["name"], [])
            # The recorded vector is the mean over the batch and spatial axes, so its
            # dimension is the channel/unit count, not the full output shape.
            dimension = (
                str(np.asarray(vector_values[frame_index]).size)
                if frame_index < len(vector_values)
                else shape_tex(layer.get("output_shape"))
            )
            vector = (
                vector_latex(vector_values[frame_index], dec=3, limit=6)
                if frame_index < len(vector_values)
                else r"[\text{aggregated}]"
            )
            text = (
                rf"$\text{{{layer['name']} ({layer['type']})}}:\quad {layer['formula']}"
                rf"\quad\bar{{\mathbf{{a}}}}_t={vector}\in\mathbb{{R}}^{{{dimension}}}"
                rf"\quad\mu={mean:.3f},\;\sigma={std:.3f},\;[\min,\max]=[{minimum:.3f},{maximum:.3f}]$"
            )
        annotations.append(
            {
                "x": 0.5,
                "y": y_position,
                "xref": "paper",
                "yref": "paper",
                "text": text,
                "showarrow": False,
                "font": {"size": 13, "color": NEURAL_COLORS["text"]},
            }
        )
    return annotations


def build_nn_activation_figure(
    model: Any,
    history: Dict[str, Any],
    *,
    input_sample: Any | None = None,
    title: str | None = None,
    frame_duration: int = 150,
    max_frames: int | None = 30,
) -> go.Figure:
    """Explain activation evolution as LaTeX definitions and compact statistics."""
    activation_names = set(history.get("activations", {}))
    layers = [layer for layer in describe_torch_model(model, input_sample) if layer["name"] in activation_names]
    if not layers:
        raise ValueError("No activation summaries were captured. Enable capture_activations in the recorder.")
    steps = _history_array(history, "steps").astype(int)
    frame_count = min(steps.size, min(len(history["activations"][layer["name"]]["mean"]) for layer in layers))
    steps = steps[:frame_count]
    selected_frames = _frame_indices(frame_count, max_frames)
    figure = go.Figure(go.Scatter(x=[], y=[], hoverinfo="skip", showlegend=False))
    figure.frames = [
        go.Frame(
            name=str(frame_index),
            data=[go.Scatter(x=[], y=[])],
            traces=[0],
            layout=go.Layout(
                annotations=_activation_annotations(layers, history, frame_index, int(steps[frame_index]))
            ),
        )
        for frame_index in selected_frames
    ]
    controls, sliders = _animation_controls(
        steps[selected_frames],
        frame_duration,
        frame_names=[str(int(index)) for index in selected_frames],
    )
    if title is None:
        title = "Activation mathematics"
    layout = neural_layout(title, height=max(610, 230 + 105 * min(len(layers), 6)))
    layout["title"]["x"] = 0.16
    layout["margin"] = {"t": 115, "r": 30, "b": 100, "l": 30}
    figure.update_layout(
        **layout,
        annotations=_activation_annotations(layers, history, 0, int(steps[0])),
        updatemenus=controls,
        sliders=sliders,
        showlegend=False,
    )
    figure.update_xaxes(visible=False, range=[0, 1])
    figure.update_yaxes(visible=False, range=[0, 1])
    return figure


__all__ = ["build_nn_activation_figure", "build_nn_training_figure", "build_nn_weight_figure"]
