"""Multivariate linear-regression visualization builder."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..theme import (
    create_annotation,
    get_base_layout,
    get_sliders,
    get_updatemenus,
    loss_line_style,
)

# Diagnostic band below the equation and loss composition (``show_diagnostics``).
DIAGNOSTIC_BAND_PX = 340
_DIAGNOSTIC_BOTTOM_PX = 52  # keeps panel axis titles above the slider
_DIAGNOSTIC_TITLE_PX = 46
DIAGNOSTIC_MAX_BARS = 10
REFERENCE_SHAPE_NAME = "mlektic-reference"
_POSITIVE_BAR = "#5b9bd5"
_NEGATIVE_BAR = "#e07b53"
_COEFFICIENT_UNITS = {
    "original": "original units",
    "scaled": "scaled units",
    "transformed": "transformed features",
}


def _padded_range(lo, hi, frac=0.06):
    span = float(hi - lo) or max(abs(float(hi)), 1.0)
    return [float(lo) - frac * span, float(hi) + frac * span]


def _bounded_range(reference, values, frac=0.06, reach=0.5):
    """Cover ``reference`` and the other ``values`` up to ``reach`` spans beyond it.

    Early replay states can predict far from the data; the range follows them
    only so far, so the fitted state keeps a readable scale.
    """
    reference = np.asarray(reference, dtype=float)
    values = np.asarray(values, dtype=float)
    lo, hi = float(np.nanmin(reference)), float(np.nanmax(reference))
    span = (hi - lo) or max(abs(hi), 1.0)
    lo = max(min(lo, float(np.nanmin(values))), lo - reach * span)
    hi = min(max(hi, float(np.nanmax(values))), hi + reach * span)
    return _padded_range(lo, hi, frac)


def _needs_single_col(values, max_digits=5):
    vals = np.asarray(values, dtype=float).ravel()
    for v in vals:
        if not np.isfinite(v):
            return True
        int_digits = len(str(int(abs(float(v)))))
        if int_digits > max_digits:
            return True
    return False

def _theta_is_big_for_t(w_hist, t, max_digits=5):
    return _needs_single_col(w_hist[t], max_digits=max_digits)

def _metric_box(title, val, x_pos, y_pos, fmt="6f"):
    return dict(
        x=x_pos, y=y_pos, xref="paper", yref="paper",
        text=f"<b>{title}</b><br>{val:{fmt}}",
        showarrow=False, xanchor="right", yanchor="bottom",
        font=dict(size=13, color="black"), bgcolor="white",
        bordercolor="black", borderwidth=1, borderpad=5,
    )

def _metric_box_matrix(title, val, x_pos, y_pos, fmt="6f"):
    return dict(
        x=x_pos, y=y_pos, xref="paper", yref="paper",
        text=f"<b>{title}</b><br>{val:{fmt}}",
        showarrow=False, xanchor="right", yanchor="bottom",
        font=dict(size=13, color="black"), bgcolor="white",
        bordercolor="black", borderwidth=1, borderpad=5,
    )

def _make_expansion_annotations(t, d, w_hist, b_hist, dec, terms_per_line, show_loss, metrics_hist):
    def model_header_latex():
        return rf"$$\hat{{y}} = \sum_{{j=1}}^{{{d}}} \theta_j x_j + \theta_0$$"

    def full_scalar_model_multiline_latex(t_idx):
        w = w_hist[t_idx]
        b = float(b_hist[t_idx])
        terms = [rf"({w[i]:.{dec}f})x_{{{i + 1}}}" for i in range(d)]
        chunks = [terms[i : i + terms_per_line] for i in range(0, len(terms), terms_per_line)]
        lines = [r"&\hat{y} = " + " + ".join(chunks[0])]
        for ch in chunks[1:]:
            lines.append(r"&\quad + " + " + ".join(ch))
        lines[-1] = lines[-1] + rf" + ({b:.{dec}f})"
        body = r" \\ ".join(lines)
        return r"$$\begin{aligned}" + body + r"\end{aligned}$$"

    ann = [
        create_annotation(model_header_latex(), x=0.02, y=0.93, size=22, yanchor="top", xanchor="left"),
        create_annotation(full_scalar_model_multiline_latex(t), x=0.02, y=0.78, size=17, yanchor="top", xanchor="left"),
    ]

    if show_loss and metrics_hist is not None:
        for i, (name, hist) in enumerate(metrics_hist.items()):
            x_pos = 0.98 - (i * 0.09)
            y_pos = 0.69
            fmt = f".{dec}f"
            ann.append(_metric_box(name, hist[t], x_pos, y_pos, fmt))
    return ann

def _make_matrix_annotations(t, d, w_hist, b_hist, dec, force_theta_one_col, show_loss, metrics_hist):
    rows = 15
    x_cols = 5
    capacity_x = rows * x_cols

    th_cols = 1 if force_theta_one_col else 5

    def model_formula_latex():
        return r"$$\hat{y}=\boldsymbol{\theta}^{\top}\mathbf{x}+\theta_0$$"

    def bias_latex(t_idx):
        return rf"$$\theta_0 = {float(b_hist[t_idx]):.{dec}f}$$"

    def x_dim_latex():
        return rf"$$\mathbf{{x}}\in\mathbb{{R}}^{{{d}}}$$"

    def theta_dim_latex():
        return rf"$$\boldsymbol{{\theta}}\in\mathbb{{R}}^{{{d}}}$$"

    def x_vector_latex():
        def cell(j): return rf"x_{{{j}}}"
        def vdots_row(): return " & ".join([r"\vdots"] * x_cols)

        lines = []
        if d <= capacity_x:
            items = [cell(j) for j in range(1, d + 1)] + [r"\;"] * (capacity_x - d)
            M = np.array(items, dtype=object).reshape(rows, x_cols)
            for r in range(rows):
                lines.append(" & ".join(M[r, c] for c in range(x_cols)))
        else:
            head_rows = rows // 2
            tail_rows = rows - head_rows - 1

            head_js = list(range(1, head_rows * x_cols + 1))
            H = np.array([cell(j) for j in head_js], dtype=object).reshape(head_rows, x_cols)
            for r in range(head_rows):
                lines.append(" & ".join(H[r, c] for c in range(x_cols)))

            lines.append(vdots_row())

            tail_count = tail_rows * x_cols
            tail_js = list(range(d - tail_count + 1, d + 1))
            T = np.array([cell(j) for j in tail_js], dtype=object).reshape(tail_rows, x_cols)
            for r in range(tail_rows):
                lines.append(" & ".join(T[r, c] for c in range(x_cols)))

        body = r" \\ ".join(lines)
        return rf"$$\mathbf{{x}} = \begin{{bmatrix}} {body} \end{{bmatrix}}$$"

    def w_matrix_latex(t_idx):
        w = np.asarray(w_hist[t_idx], dtype=float).ravel()
        d_local = w.size

        def fmt(x): return rf"{x:.{dec}f}"

        if th_cols == 1:
            if d_local <= rows:
                lines = [fmt(w[i]) for i in range(d_local)] + [r"\;"] * (rows - d_local)
            else:
                head_rows = rows // 2
                tail_rows = rows - head_rows - 1
                lines = [fmt(v) for v in w[:head_rows]] + [r"\vdots"] + [fmt(v) for v in w[-tail_rows:]]
            body = r" \\ ".join(lines)
            return rf"$$\boldsymbol{{\theta}} = \begin{{bmatrix}} {body} \end{{bmatrix}}$$"

        th_capacity = rows * th_cols
        def vdots_row(): return " & ".join([r"\vdots"] * th_cols)

        lines = []
        if d_local <= th_capacity:
            padded = np.full(th_capacity, np.nan, dtype=float)
            padded[:d_local] = w
            W = padded.reshape(rows, th_cols)
            for r in range(rows):
                row_items = [r"\;" if np.isnan(W[r, c]) else fmt(W[r, c]) for c in range(th_cols)]
                lines.append(" & ".join(row_items))
        else:
            head_rows = rows // 2
            tail_rows = rows - head_rows - 1
            H = w[: head_rows * th_cols].reshape(head_rows, th_cols)
            for r in range(head_rows):
                lines.append(" & ".join(fmt(H[r, c]) for c in range(th_cols)))
            lines.append(vdots_row())
            T = w[-(tail_rows * th_cols) :].reshape(tail_rows, th_cols)
            for r in range(tail_rows):
                lines.append(" & ".join(fmt(T[r, c]) for c in range(th_cols)))

        body = r" \\ ".join(lines)
        return rf"$$\boldsymbol{{\theta}} = \begin{{bmatrix}} {body} \end{{bmatrix}}$$"

    def scalar_model_compact_latex(t_idx):
        w = np.asarray(w_hist[t_idx], dtype=float).ravel()
        b = float(b_hist[t_idx])
        last = d
        if th_cols == 1:
            return r"$$\hat{y} = " + rf"({w[0]:.{dec}f})x_1 " + rf"+ \cdots + ({w[last - 1]:.{dec}f})x_{{{last}}} " + rf"+ ({b:.{dec}f}) $$"
        return r"$$\hat{y} = " + rf"({w[0]:.{dec}f})x_1 " + rf"+ ({w[1]:.{dec}f})x_2 " + rf"+ ({w[2]:.{dec}f})x_3 " + rf"+ ({w[3]:.{dec}f})x_4 " + rf"+ \cdots + ({w[last - 1]:.{dec}f})x_{{{last}}} " + rf"+ ({b:.{dec}f}) $$"

    ann = [
        create_annotation(model_formula_latex(), x=0.02, y=0.995, size=22, yanchor="top", xanchor="left"),
        create_annotation(bias_latex(t), x=0.02, y=0.938, size=18, yanchor="top", xanchor="left"),
        create_annotation(x_dim_latex(), x=0.02, y=0.83, size=14, yanchor="bottom", xanchor="left"),
        create_annotation(theta_dim_latex(), x=0.30, y=0.83, size=14, yanchor="bottom", xanchor="left"),
        create_annotation(x_vector_latex(), x=0.02, y=0.48, size=15, yanchor="middle", xanchor="left"),
        create_annotation(w_matrix_latex(t), x=0.30, y=0.48, size=15, yanchor="middle", xanchor="left"),
        create_annotation(scalar_model_compact_latex(t), x=0.02, y=0.01, size=16, yanchor="middle", xanchor="left"),
    ]

    if show_loss:
        if metrics_hist is not None:
            for i, (name, hist) in enumerate(metrics_hist.items()):
                x_pos = 0.98 - (i * 0.09)
                y_pos = 0.69
                fmt = f".{dec}f"
                ann.append(_metric_box_matrix(name, hist[t], x_pos, y_pos, fmt))
    return ann

def build_multivar_lr_figure(
    X,
    y,
    w_hist,
    b_hist,
    *,
    loss_hist=None,
    metrics_hist=None,
    show_loss=True,
    history_kind="iterative",
    title=None,
    strict_loss=False,
    terms_per_line=5,
    dec=4,
    frame_duration=80,
    threshold_dense=100,
    theme=None,
    show_diagnostics=False,
    prediction_sample=None,
    coefficient_space=None,
):
    """Build a multivariable visualization for d > 2.

    ``show_diagnostics`` adds a band of three animated panels below the
    equation and loss composition: the coefficients ``θ_j`` as bars (at most
    ``DIAGNOSTIC_MAX_BARS``, the largest ``|θ_j|`` of the last state), the
    predicted values against the observed ones, and the residuals against the
    predictions. ``prediction_sample`` (``{"indices", "y_true", "y_pred"}``,
    ``y_pred`` of shape ``(steps, m)``) supplies the predictions, computed by
    the history engine in the coefficients' own feature space.
    """
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    w_hist = np.asarray(w_hist, dtype=float)
    b_hist = np.asarray(b_hist, dtype=float).ravel()

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    if w_hist.ndim == 1:
        steps_n = int(b_hist.size)
        if steps_n < 1:
            raise ValueError("Need at least 1 step to animate.")
        if w_hist.size % steps_n != 0:
            raise ValueError("w_hist is 1D but cannot be reshaped to (steps, d) using b_hist length.")
        d = int(w_hist.size // steps_n)
        w_hist = w_hist.reshape(steps_n, d)
    else:
        steps_n = int(b_hist.size)
        if steps_n < 1:
            raise ValueError("Need at least 1 step to animate.")
        if w_hist.ndim != 2:
            raise ValueError("w_hist must have shape (steps, d).")
        if w_hist.shape[0] != steps_n:
            raise ValueError("w_hist must have shape (steps, d) and match b_hist length.")
        d = int(w_hist.shape[1])

    d_X = int(X.shape[1])
    if d_X != d:
        raise ValueError(
            f"X has d={d_X} features but w_hist has d={d}. For d>2 visualization we require theta compatible with X."
        )

    if d <= 2:
        raise ValueError("This figure is intended for d > 2. Use 1D/2D figures for d<=2.")

    if title is None:
        title = f"Multivariable Linear Regression Model ({d} variables)"

    if show_diagnostics:
        if prediction_sample is None:
            raise ValueError("show_diagnostics=True requires the history's prediction_sample.")
        sample_true = np.asarray(prediction_sample["y_true"], dtype=float).ravel()
        sample_pred = np.asarray(prediction_sample["y_pred"], dtype=float)
        if sample_pred.ndim != 2 or sample_pred.shape != (steps_n, sample_true.size):
            raise ValueError("prediction_sample['y_pred'] must have shape (steps, sampled points).")

    if show_loss:
        if loss_hist is None:
            raise ValueError("show_loss=True requires loss_hist.")
        loss_hist = np.asarray(loss_hist, dtype=float).ravel()
        if loss_hist.size != steps_n:
            raise ValueError("loss_hist must have the same length as b_hist.")

    step_axis_list = np.arange(steps_n).tolist()

    if show_loss:
        loss_hist_list = loss_hist.tolist()
        lmin, lmax = float(loss_hist.min()), float(loss_hist.max())
        lpad = 0.08 * ((lmax - lmin) + 1e-9)

    force_matrix_for_dense = False
    for t in range(steps_n):
        if _theta_is_big_for_t(w_hist, t):
            force_matrix_for_dense = True
            break

    is_expansion_mode = (d <= threshold_dense and not force_matrix_for_dense)
    compact_expansion = is_expansion_mode and d <= 10

    if is_expansion_mode:
        def _get_ann(t):
            return _make_expansion_annotations(t, d, w_hist, b_hist, dec, terms_per_line, show_loss, metrics_hist)
        updatemenus_y = 1.10
    else:
        force_theta_one_col = force_matrix_for_dense
        def _get_ann(t):
            return _make_matrix_annotations(t, d, w_hist, b_hist, dec, force_theta_one_col, show_loss, metrics_hist)
        updatemenus_y = 1.11

    if show_loss:
        fig = make_subplots(
            rows=1,
            cols=2,
            column_widths=[0.64, 0.36] if compact_expansion else [0.75, 0.25],
            horizontal_spacing=0.04,
            specs=[[{"type": "xy"}, {"type": "xy"}]],
        )
        fig.add_trace(
            go.Scatter(
                x=[step if i == 0 else None for i, step in enumerate(step_axis_list)],
                y=[val if i == 0 else None for i, val in enumerate(loss_hist_list)],
                mode="lines",
                name="Loss",
                line=loss_line_style(theme=theme),
                uid="LOSS_LINE",
            ),
            row=1,
            col=2,
        )
    else:
        fig = make_subplots(rows=1, cols=1, specs=[[{"type": "xy"}]])

    frames = []
    for t in range(steps_n):
        if show_loss:
            loss_trace = go.Scatter(
                x=[step if i <= t else None for i, step in enumerate(step_axis_list)],
                y=[val if i <= t else None for i, val in enumerate(loss_hist_list)],
                mode="lines",
                line=loss_line_style(theme=theme),
                uid="LOSS_LINE",
            )
        frames.append(
            go.Frame(
                name=str(t),
                data=[loss_trace] if show_loss else [],
                traces=[0] if show_loss else [],
                layout=go.Layout(annotations=_get_ann(t)),
            )
        )
    fig.frames = frames

    base_layout = get_base_layout(
        title=title,
        margin_t=110,
        height=640 if compact_expansion else 760,
        theme=theme,
    )
    updatemenus = get_updatemenus(frame_duration, y=updatemenus_y, theme=theme)
    loss_domain = [0.12, 0.68] if compact_expansion else [0.25, 0.65]

    def lift(y):
        return y

    if show_diagnostics:
        # The band is added below the composition, which keeps its pixel size:
        # its equations and cards are sized in pixels, so compressing it would
        # make them collide.
        margin = base_layout["margin"]
        composition_px = base_layout["height"] - margin["t"] - margin["b"]
        base_layout["height"] += DIAGNOSTIC_BAND_PX
        band = DIAGNOSTIC_BAND_PX / (composition_px + DIAGNOSTIC_BAND_PX)

        def lift(y):
            return band + float(y) * (1.0 - band)

        loss_domain = [lift(value) for value in loss_domain]
        for menu in updatemenus:
            menu["y"] = lift(menu["y"])
        for frame in fig.frames:
            frame.layout.annotations = _lift_annotations(frame.layout.annotations, lift)

    # Inside the loss panel's top-right corner (a falling curve leaves it empty;
    # the legend pass moves it if not), clear of the axis tick labels below.
    legend = dict(x=0.995, y=loss_domain[1] - 0.01, xanchor="right", yanchor="top")
    fig.update_layout(
        **base_layout,
        showlegend=True,
        legend=legend,
        sliders=get_sliders(steps_n, theme=theme),
        updatemenus=updatemenus,
        annotations=_lift_annotations(_get_ann(0), lift),
    )

    if show_loss:
        fig.update_xaxes(title="Step", range=[0, steps_n - 1], row=1, col=2)
        fig.update_yaxes(title="Loss", range=[lmin - lpad, lmax + lpad], domain=loss_domain, row=1, col=2)
    fig.update_xaxes(visible=False, row=1, col=1, range=[0, 1])
    fig.update_yaxes(visible=False, row=1, col=1, range=[0, 1], domain=[lift(0.0), 1.0])

    if show_diagnostics:
        plot_px = base_layout["height"] - base_layout["margin"]["t"] - base_layout["margin"]["b"]
        _add_diagnostic_band(
            fig,
            w_hist,
            sample_true,
            sample_pred,
            domain_y=[
                _DIAGNOSTIC_BOTTOM_PX / plot_px,
                (DIAGNOSTIC_BAND_PX - _DIAGNOSTIC_TITLE_PX) / plot_px,
            ],
            title_y=(DIAGNOSTIC_BAND_PX - _DIAGNOSTIC_TITLE_PX / 2) / plot_px,
            coefficient_space=coefficient_space,
            n_points=int(len(np.asarray(X))),
        )
    return fig


def _lift_annotations(annotations, lift):
    """Move paper-referenced annotations into the lifted composition."""
    lifted = []
    for annotation in annotations or ():
        item = annotation if isinstance(annotation, dict) else annotation.to_plotly_json()
        item = dict(item)
        if item.get("yref", "paper") == "paper" and item.get("y") is not None:
            item["y"] = lift(item["y"])
        lifted.append(item)
    return lifted


def _coefficient_order(w_final):
    """Indices of the bars: every coefficient, or the largest ``|θ_j|`` at the last state."""
    d = w_final.size
    if d <= DIAGNOSTIC_MAX_BARS:
        return np.arange(d)
    largest = np.argsort(-np.abs(w_final), kind="stable")[:DIAGNOSTIC_MAX_BARS]
    return np.sort(largest)


def _add_diagnostic_band(fig, w_hist, y_true, y_pred, *, domain_y, title_y, coefficient_space, n_points):
    """Coefficients, predicted vs observed, and residuals, animated with the frames."""
    steps_n, d = w_hist.shape
    first_axis = 1 + sum(1 for key in fig.layout.to_plotly_json() if key.startswith("xaxis"))
    columns = ([0.0, 0.27], [0.365, 0.635], [0.73, 1.0])
    axes = [str(first_axis + k) for k in range(3)]
    for k, (axis, domain_x) in enumerate(zip(axes, columns)):
        fig.layout[f"xaxis{axis}"] = dict(domain=list(domain_x), anchor=f"y{axis}")
        fig.layout[f"yaxis{axis}"] = dict(domain=list(domain_y), anchor=f"x{axis}")

    order = _coefficient_order(np.asarray(w_hist[-1], dtype=float))
    labels = [f"θ<sub>{j + 1}</sub>" for j in order]
    shown = w_hist[:, order]
    bar_range = _padded_range(min(0.0, float(shown.min())), max(0.0, float(shown.max())))
    residuals = y_true[None, :] - y_pred
    prediction_range = _bounded_range(np.concatenate([y_true, y_pred[-1]]), y_pred)
    residual_bound = _bounded_range(np.abs(residuals[-1]), np.abs(residuals))[1]

    def bars(t):
        values = shown[t]
        return go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=[_POSITIVE_BAR if value >= 0 else _NEGATIVE_BAR for value in values]),
            name="Coefficients",
            showlegend=False,
            hovertemplate="%{y} = %{x:.4f}<extra></extra>",
            xaxis=f"x{axes[0]}",
            yaxis=f"y{axes[0]}",
            uid="DIAG_COEFFICIENTS",
        )

    def points(t, residual):
        return go.Scatter(
            x=y_true if not residual else y_pred[t],
            y=y_pred[t] if not residual else residuals[t],
            mode="markers",
            name="Data",
            marker=dict(size=5, opacity=0.75),
            showlegend=False,
            hoverinfo="skip",
            xaxis=f"x{axes[1 + residual]}",
            yaxis=f"y{axes[1 + residual]}",
            uid="DIAG_RESIDUALS" if residual else "DIAG_PREDICTIONS",
        )

    first_trace = len(fig.data)
    fig.add_trace(bars(0))
    fig.add_trace(points(0, False))
    fig.add_trace(points(0, True))
    animated = [first_trace, first_trace + 1, first_trace + 2]
    for t, frame in enumerate(fig.frames):
        frame.data = [*(frame.data or ()), bars(t), points(t, False), points(t, True)]
        frame.traces = [*(frame.traces or ()), *animated]

    units = _COEFFICIENT_UNITS.get(coefficient_space, "fitted units")
    fig.layout[f"xaxis{axes[0]}"].update(title=f"θⱼ ({units})", range=bar_range, zeroline=True)
    fig.layout[f"yaxis{axes[0]}"].update(autorange="reversed", tickfont=dict(size=11))
    fig.layout[f"xaxis{axes[1]}"].update(title="Observed y", range=prediction_range)
    fig.layout[f"yaxis{axes[1]}"].update(title="Predicted ŷ", range=prediction_range)
    fig.layout[f"xaxis{axes[2]}"].update(title="Predicted ŷ", range=prediction_range)
    fig.layout[f"yaxis{axes[2]}"].update(title="y − ŷ", range=[-residual_bound, residual_bound])

    reference = dict(color="rgba(255,255,255,0.55)", width=1.2, dash="dash")
    fig.add_shape(
        type="line", xref=f"x{axes[1]}", yref=f"y{axes[1]}", name=REFERENCE_SHAPE_NAME,
        x0=prediction_range[0], y0=prediction_range[0], x1=prediction_range[1], y1=prediction_range[1],
        line=reference, layer="below",
    )
    fig.add_shape(
        type="line", xref=f"x{axes[2]}", yref=f"y{axes[2]}", name=REFERENCE_SHAPE_NAME,
        x0=prediction_range[0], y0=0.0, x1=prediction_range[1], y1=0.0,
        line=reference, layer="below",
    )

    hidden = d - len(order)
    coefficient_title = "<b>Coefficients</b>" + (f" · {len(order)} of {d}, largest |θⱼ|" if hidden else "")
    sampled = y_true.size < n_points
    point_note = f" · {y_true.size} of {n_points} points" if sampled else ""
    titles = (coefficient_title, "<b>Predicted vs observed</b>" + point_note, "<b>Residuals</b>" + point_note)
    titles_annotations = [
        dict(
            x=(domain_x[0] + domain_x[1]) / 2, y=title_y, xref="paper", yref="paper",
            text=text, showarrow=False, xanchor="center", yanchor="middle", font=dict(size=13),
        )
        for text, domain_x in zip(titles, columns)
    ]
    fig.layout.annotations = [*(fig.layout.annotations or ()), *titles_annotations]
    for frame in fig.frames:
        frame.layout.annotations = [*(frame.layout.annotations or ()), *titles_annotations]
    metadata = dict(fig.layout.meta or {}) if isinstance(fig.layout.meta, dict) else {}
    metadata["mlektic_diagnostics"] = {
        "coefficient_indices": [int(j) for j in order],
        "coefficient_space": coefficient_space,
        "sampled_points": int(y_true.size),
        "total_points": int(n_points),
        "panels": ["coefficients", "predicted_vs_observed", "residuals"],
    }
    fig.update_layout(meta=metadata)

__all__ = ["build_multivar_lr_figure"]
