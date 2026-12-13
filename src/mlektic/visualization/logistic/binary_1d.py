"""Binary logistic-regression (1D) figure builder."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ...utils.math import _sigmoid
from ..feature_terms import numeric_sum_latex, symbolic_sum_latex
from ..skins.roles import DECISION_POINT_UID
from ..theme import (
    create_annotation,
    data_marker_style,
    get_base_layout,
    get_legend_props,
    get_sliders,
    get_updatemenus,
    loss_line_style,
    model_line_style,
)

# Same neutral stroke as the threshold line; the theme pass recolours both.
_DECISION_COLOR = "rgba(255,255,255,0.75)"


def decision_points(x_grid, probabilities, threshold):
    """Return the inputs where a 1D probability curve crosses ``threshold``.

    The crossing is found on the logit scale, ``ln(p/(1-p)) - ln(τ/(1-τ))``,
    by linear interpolation between grid points. The logit of an affine model
    is affine in ``x``, so for it the result is exact; for a transformed
    model (for example polynomial features) it is the crossing of the plotted
    curve. Each item is ``(x*, direction)`` with ``direction`` ``+1`` where
    the probability rises through the threshold and ``-1`` where it falls.
    """
    x_grid = np.asarray(x_grid, dtype=float).ravel()
    p = np.clip(np.asarray(probabilities, dtype=float).ravel(), 1e-15, 1.0 - 1e-15)
    gap = np.log(p / (1.0 - p)) - np.log(threshold / (1.0 - threshold))
    if x_grid.size < 2 or np.all(gap == 0.0):
        return []
    last = x_grid.size - 1
    points = []
    for i in range(x_grid.size):
        if gap[i] == 0.0:
            if i > 0 and gap[i - 1] == 0.0:
                continue
            rise = gap[min(i + 1, last)] - gap[max(i - 1, 0)]
            points.append((float(x_grid[i]), -1 if rise < 0 else 1))
        elif i < last and gap[i] * gap[i + 1] < 0.0:
            share = gap[i] / (gap[i] - gap[i + 1])
            x_star = x_grid[i] + share * (x_grid[i + 1] - x_grid[i])
            points.append((float(x_star), 1 if gap[i + 1] > gap[i] else -1))
    return points


def _decision_point_trace(points, threshold, y_range, slots):
    """A dotted vertical line through every crossing, with a dot at ``(x*, τ)``.

    Every frame carries ``slots`` crossings (empty ones have no coordinates),
    so the animated trace keeps one point count from frame to frame.
    """
    xs, ys = [], []
    for slot in range(slots):
        if slot < len(points):
            x_star = points[slot][0]
            xs += [x_star, x_star, x_star, None]
            ys += [y_range[0], threshold, y_range[1], None]
        else:
            xs += [None] * 4
            ys += [None] * 4
    return go.Scatter(
        x=xs,
        y=ys,
        mode="lines+markers",
        name="Decision point",
        line=dict(color=_DECISION_COLOR, width=1.5, dash="dot"),
        marker=dict(color=_DECISION_COLOR, size=[0, 9, 0, 0] * slots, line=dict(width=0)),
        cliponaxis=False,
        hoverinfo="skip",
        showlegend=False,
        uid=DECISION_POINT_UID,
    )


def _decision_point_annotations(points, threshold, dec):
    """Plain-text ``x* = …`` labels below each crossing, on the side the curve leaves free.

    Labels are frame annotations rather than scatter text: a frame replaces
    its annotations whole, while an animated scatter does not create text
    for points that a later frame adds.
    """
    return [
        dict(
            x=x_star,
            y=threshold,
            xref="x",
            yref="y",
            text=f"<i>x</i>* = {x_star:.{dec}f}",
            showarrow=False,
            # A rising curve leaves the lower right free; a falling one the lower left.
            xanchor="left" if direction > 0 else "right",
            yanchor="top",
            xshift=6 if direction > 0 else -6,
            yshift=-4,
            font=dict(size=12, color=_DECISION_COLOR),
            name=DECISION_POINT_UID,
        )
        for x_star, direction in points
    ]


def build_binary_simple_logistic_figure(
    x1,
    y,
    w_hist=None,
    b_hist=None,
    *,
    p_line_hist=None,
    x1_grid=None,
    loss_hist=None,
    metrics_hist=None,
    show_loss=False,
    classes=None,
    show_class_labels=False,
    history_kind="iterative",
    title="Binary Logistic Regression (1 variable)",
    strict_loss=False,
    dec=4,
    jitter=0.03,
    frame_duration=80,
    theme=None,
    feature_names=None,
    decision_threshold=None,
):
    """Internal method to build build_binary_simple_logistic_figure.

    ``decision_threshold`` (a probability strictly between 0 and 1) adds an
    animated decision point: a dotted vertical line and a label ``x* = …`` at
    every input where the current probability curve crosses it. ``None``
    keeps the classic figure.

    ``feature_names`` are the canonical transformed features (for example
    ``["x_1", "x_1^2"]``) when the model is linear in ``u = φ(x_1)`` rather than
    in ``x_1``; the curve stays in raw ``x_1`` and the score is written in ``u``.
    """
    transformed_names = list(feature_names) if feature_names is not None and len(feature_names) > 1 else None
    classes = np.asarray([0, 1] if classes is None else classes).ravel()
    if classes.size != 2:
        raise ValueError("classes must contain exactly two fitted labels.")
    class_ticks = (
        [f"0 - {classes[0]}", "0.5", f"1 - {classes[1]}"]
        if show_class_labels
        else ["0", "0.5", "1"]
    )
    x1 = np.asarray(x1).ravel()
    y = np.asarray(y).ravel().astype(float)
    y_jitter = y + np.random.uniform(-jitter, jitter, size=y.size)

    use_pred_grid = p_line_hist is not None

    if use_pred_grid:
        p_line_hist = np.asarray(p_line_hist, dtype=float)
        if x1_grid is None:
            raise ValueError("If p_line_hist is provided, x1_grid must be provided.")
        x1_grid = np.asarray(x1_grid, dtype=float).ravel()

        if p_line_hist.ndim != 2:
            raise ValueError("p_line_hist must have shape (steps, grid_points).")
        if p_line_hist.shape[1] != x1_grid.size:
            raise ValueError("p_line_hist second dim must match x1_grid size.")

        steps_n = int(p_line_hist.shape[0])

        def p_line(t):
            return p_line_hist[t]

        w_disp = None
        b_disp = None
        if w_hist is not None and b_hist is not None:
            w_arr = np.asarray(w_hist, dtype=float)
            b_arr = np.asarray(b_hist, dtype=float).ravel()
            if transformed_names is not None:
                if w_arr.ndim == 2 and w_arr.shape == (steps_n, len(transformed_names)) and b_arr.size == steps_n:
                    w_disp = w_arr
                    b_disp = b_arr
            else:
                if w_arr.ndim == 2 and w_arr.shape[1] == 1:
                    w_arr = w_arr[:, 0]
                if w_arr.ndim == 1 and w_arr.size == steps_n and b_arr.size == steps_n:
                    w_disp = w_arr
                    b_disp = b_arr

        def formula_text():
            if transformed_names is not None:
                score = symbolic_sum_latex(transformed_names, lambda j: rf"\theta_{{{j}}}", r"\theta_0")
                return rf"$\hat{{p}}(Y=c_1\mid x_1)=\sigma(z),\;\; z={score}$"
            return r"$\hat{p}(Y=c_1\mid x_1)=\sigma(z),\;\; z=\theta_1x_1+\theta_0$"

        def eq_text(t):
            if transformed_names is not None and w_disp is not None:
                score = numeric_sum_latex(w_disp[t], b_disp[t], transformed_names, dec)
                return rf"$\sigma(z)=\dfrac{{1}}{{1+e^{{-z}}}},\;\; z={score}$"
            if w_disp is None:
                return r"$\sigma(z)=\dfrac{1}{1+e^{-z}},\;\;\hat{p}(Y=c_1\mid x_1)=f(x_1)$"
            return (
                r"$\sigma(z)=\dfrac{1}{1+e^{-z}}"
                + rf"=\dfrac{{1}}{{1+e^{{-\left(({w_disp[t]:.{dec}f})x_1+({b_disp[t]:.{dec}f})\right)}}}},\;\; z=({w_disp[t]:.{dec}f})x_1+({b_disp[t]:.{dec}f})$"
            )

        x_min, x_max = float(x1_grid.min()), float(x1_grid.max())

    else:
        if w_hist is None or b_hist is None:
            raise ValueError("Legacy mode requires w_hist and b_hist. Prefer p_line_hist + x1_grid.")

        w_hist = np.asarray(w_hist, dtype=float)
        b_hist = np.asarray(b_hist, dtype=float).ravel()
        steps_n = int(b_hist.size)

        if w_hist.ndim == 1:
            w_hist = w_hist.reshape(-1, 1)
        if w_hist.shape[0] != steps_n:
            raise ValueError("w_hist and b_hist must have same number of steps.")
        if w_hist.shape[1] != 1:
            raise ValueError(f"Binary 1D logistic expects 1 weight, got d={w_hist.shape[1]}.")

        x_min, x_max = float(x1.min()), float(x1.max())
        x1_grid = np.linspace(x_min, x_max, 300)

        def p_line(t):
            w1 = float(w_hist[t, 0])
            b = float(b_hist[t])
            return _sigmoid(w1 * x1_grid + b)

        def formula_text():
            return r"$\hat{p}(Y=c_1\mid x_1)=\sigma(z),\;\; z=\theta_1x_1+\theta_0$"

        def eq_text(t):
            w1 = float(w_hist[t, 0])
            b = float(b_hist[t])
            return (
                r"$\sigma(z)=\dfrac{1}{1+e^{-z}}"
                + rf"=\dfrac{{1}}{{1+e^{{-\left(({w1:.{dec}f})x_1+({b:.{dec}f})\right)}}}},\;\; z=({w1:.{dec}f})x_1+({b:.{dec}f})$"
            )

    if steps_n < 1:
        raise ValueError("Need at least 1 step to animate.")

    if show_loss:
        if loss_hist is None:
            raise ValueError("show_loss=True requires loss_hist.")
        loss_hist = np.asarray(loss_hist, dtype=float).ravel()
        if loss_hist.size != steps_n:
            raise ValueError("loss_hist must have same length as steps.")

    step_axis = np.arange(steps_n)

    if show_loss:
        theta_y = 1.25
        eq_y = 1.08
        margin_t = 180
    else:
        theta_y = 1.25
        eq_y = 1.08
        margin_t = 180

    def formula_annotation():
        return create_annotation(formula_text(), y=theta_y)

    def eq_annotation(t):
        return create_annotation(eq_text(t), y=eq_y)

    def _pad(lo, hi, frac=0.10):
        span = (hi - lo) + 1e-9
        return [lo - frac * span, hi + frac * span]

    x_range = _pad(x_min, x_max)
    y_range = [-0.08, 1.08]

    if decision_threshold is not None:
        decision_threshold = float(decision_threshold)
        if not 0.0 < decision_threshold < 1.0:
            raise ValueError("decision_threshold must be strictly between 0 and 1.")
        decision_hist = [decision_points(x1_grid, p_line(t), decision_threshold) for t in range(steps_n)]
        decision_slots = max(1, max(len(points) for points in decision_hist))

    def decision_trace(t):
        return _decision_point_trace(decision_hist[t], decision_threshold, y_range, decision_slots)

    def decision_annotations(t):
        if decision_threshold is None:
            return []
        return _decision_point_annotations(decision_hist[t], decision_threshold, dec)

    def with_decision(fig):
        if decision_threshold is None:
            return fig
        metadata = dict(fig.layout.meta or {}) if isinstance(fig.layout.meta, dict) else {}
        metadata["mlektic_decision_point"] = {
            "threshold": decision_threshold,
            "uid": DECISION_POINT_UID,
            "final": [x_star for x_star, _ in decision_hist[-1]],
            "method": "logit-linear interpolation on the plotted grid",
        }
        fig.update_layout(meta=metadata)
        return fig

    if show_loss:
        lmin, lmax = float(loss_hist.min()), float(loss_hist.max())
        lpad = 0.10 * (lmax - lmin + 1e-9)

    if show_loss:
        fig = make_subplots(
            rows=1,
            cols=2,
            column_widths=[0.62, 0.38],
            horizontal_spacing=0.08,
            specs=[[{"type": "xy"}, {"type": "xy"}]],
        )

        def metrics_annotations(t):
            ann = []
            if metrics_hist is not None:
                for i, (name, hist) in enumerate(metrics_hist.items()):
                    val = hist[t]
                    y_pos = 0.95 - (i * 0.18)
                    fmt = ".6f" if name.lower() == "log-loss" else ".4f"
                    ann.append(dict(
                        x=0.98, y=y_pos, xref="paper", yref="paper",
                        text=f"<b>{name}</b><br>{val:{fmt}}", showarrow=False,
                        xanchor="right", yanchor="top", font=dict(size=13, color="black"),
                        bgcolor="white", bordercolor="black", borderwidth=1, borderpad=5
                    ))
            return ann

        fig.add_trace(
            go.Scatter(
                x=x1,
                y=y_jitter,
                mode="markers",
                name="Data",
                marker=data_marker_style(theme=theme),
                legendgroup="fit",
                showlegend=True,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=x1_grid,
                y=p_line(0),
                mode="lines",
                name="Probability Curve",
                line=model_line_style(theme=theme),
                hoverlabel=dict(bgcolor="white", font=dict(color="black")),
                legendgroup="fit",
                showlegend=True,
                uid="MODEL_LINE",
            ),
            row=1,
            col=1,
        )

        step_axis_list = step_axis.tolist()
        loss_hist_list = loss_hist.tolist()

        fig.add_trace(
            go.Scatter(
                x=[step if i == 0 else None for i, step in enumerate(step_axis_list)],
                y=[val if i == 0 else None for i, val in enumerate(loss_hist_list)],
                mode="lines",
                name="Log-loss",
                line=loss_line_style(theme=theme),
                legendgroup="loss",
                showlegend=True,
                uid="LOSS_LINE",
            ),
            row=1,
            col=2,
        )
        if decision_threshold is not None:
            fig.add_trace(decision_trace(0), row=1, col=1)
        animated = [1, 2] + ([3] if decision_threshold is not None else [])

        frames = []
        for t in range(steps_n):
            frames.append(
                go.Frame(
                    name=str(t),
                    data=[
                        go.Scatter(x=x1_grid, y=p_line(t), mode="lines", name="Probability Curve", line=model_line_style(theme=theme), hoverlabel=dict(bgcolor="white", font=dict(color="black")), uid="MODEL_LINE"),
                        go.Scatter(
                            x=[step if i <= t else None for i, step in enumerate(step_axis_list)],
                            y=[val if i <= t else None for i, val in enumerate(loss_hist_list)],
                            mode="lines",
                            line=loss_line_style(theme=theme),
                            uid="LOSS_LINE",
                        ),
                    ]
                    + ([decision_trace(t)] if decision_threshold is not None else []),
                    traces=animated,
                    layout=go.Layout(
                        annotations=[formula_annotation(), eq_annotation(t)] + metrics_annotations(t) + decision_annotations(t)
                    ),
                )
            )
        fig.frames = frames

        fig.update_layout(
            **get_base_layout(title=title, margin_t=margin_t, theme=theme),
            annotations=[formula_annotation(), eq_annotation(0)] + metrics_annotations(0) + decision_annotations(0),
            legend=dict(orientation="v", **get_legend_props(x=0.49, theme=theme)),
            legend2=dict(orientation="v", **get_legend_props(x=0.985, y=0.30, yanchor="middle", theme=theme)),
            sliders=get_sliders(steps_n, theme=theme),
            updatemenus=get_updatemenus(frame_duration, theme=theme),
        )

        fig.data[2].update(legend="legend2")
        fig.update_xaxes(title="x₁", range=x_range, row=1, col=1)
        fig.update_yaxes(
            title="P(class 1 | x)", range=y_range,
            tickvals=[0.0, 0.5, 1.0], ticktext=class_ticks, row=1, col=1,
        )
        fig.update_xaxes(title="Step", range=[0, steps_n - 1], row=1, col=2)
        fig.update_yaxes(title="Log-loss", range=[lmin - lpad, lmax + lpad], row=1, col=2)
        return with_decision(fig)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x1,
            y=y_jitter,
            mode="markers",
            name="Data",
            marker=data_marker_style(theme=theme),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x1_grid,
            y=p_line(0),
            mode="lines",
            name="Probability Curve",
            line=model_line_style(theme=theme),
            hoverlabel=dict(bgcolor="white", font=dict(color="black")),
            uid="MODEL_LINE",
        )
    )
    if decision_threshold is not None:
        fig.add_trace(decision_trace(0))
    animated = [1] + ([2] if decision_threshold is not None else [])

    frames = []
    for t in range(steps_n):
        frames.append(
            go.Frame(
                name=str(t),
                data=[go.Scatter(x=x1_grid, y=p_line(t), mode="lines", name="Probability Curve", line=model_line_style(theme=theme), hoverlabel=dict(bgcolor="white", font=dict(color="black")), uid="MODEL_LINE")]
                + ([decision_trace(t)] if decision_threshold is not None else []),
                traces=animated,
                layout=go.Layout(annotations=[formula_annotation(), eq_annotation(t)] + decision_annotations(t)),
            )
        )
    fig.frames = frames

    fig.update_layout(
        **get_base_layout(title=title, margin_t=margin_t, theme=theme),
        annotations=[formula_annotation(), eq_annotation(0)] + decision_annotations(0),
        legend=get_legend_props(theme=theme),
        xaxis=dict(title="x₁", range=x_range),
        yaxis=dict(
            title="P(class 1 | x)", range=y_range,
            tickvals=[0.0, 0.5, 1.0], ticktext=class_ticks,
        ),
        sliders=get_sliders(steps_n, theme=theme),
        updatemenus=get_updatemenus(frame_duration, theme=theme),
    )

    return with_decision(fig)


__all__ = ["DECISION_POINT_UID", "build_binary_simple_logistic_figure", "decision_points"]
