"""Multiclass logistic-regression (1D) figure builder."""

from __future__ import annotations

import re

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ...utils.probability import multiclass_link_latex, multiclass_probabilities
from ..feature_terms import coefficient_text
from ..theme import (
    get_base_layout,
    get_legend_props,
    get_sliders,
    get_updatemenus,
)
from ._math_layout import (
    MULTICLASS_ELLIPSIS_FONT_SIZE,
    MULTICLASS_MENU_Y,
    MULTICLASS_PROBABILITY_FONT_SIZE,
    _with_fixed_height,
    transformed_parameters_latex,
    transformed_probability_latex,
    transformed_row1_latex,
    transformed_row3_latex,
    transformed_scores_latex,
)


def _row1_formula_latex(K):
    return rf"$$\mathbf{{z}}=\Theta^\top\mathbf{{x}}+\boldsymbol{{\theta}}_0,\quad \mathbf{{x}}=(x_1)\in\mathbb{{R}}^1,\quad \Theta\in\mathbb{{R}}^{{1\times {K}}},\quad \boldsymbol{{\theta}}_0\in\mathbb{{R}}^{{{K}}},\quad K={K}$$"

def _row3_formula_latex(K, probability_link):
    definition = multiclass_link_latex(probability_link, K)
    if probability_link == "ovr":
        link, probability = definition.split(r",\qquad ", 1)
        definition = rf"{probability},\quad {link}"
    return rf"$${definition},\quad z_k(\mathbf{{x}})=\theta_{{0,k}}+\theta_{{1,k}}x_1,\quad k=0,\ldots,{K - 1}$$"

def _theta_matrix_latex_math_style(w_hist, b_hist, t, max_elems, dec):
    theta = np.asarray(w_hist[t, 0], dtype=float)
    bias = np.asarray(b_hist[t], dtype=float)
    K_local = theta.size

    def fmt(v):
        return rf"{v:.{dec}f}"

    if K_local <= max_elems:
        indices = list(range(K_local))
        theta_items = [fmt(theta[j]) for j in indices]
        bias_items = [fmt(bias[j]) for j in indices]
    else:
        head = max(1, (max_elems - 1) // 2)
        tail = max(1, max_elems - head - 1)
        indices = list(range(head)) + list(range(K_local - tail, K_local))
        theta_items = [fmt(theta[j]) for j in indices[:head]] + [r"\cdots"] + [fmt(theta[j]) for j in indices[head:]]
        bias_items = [fmt(bias[j]) for j in indices[:head]] + [r"\cdots"] + [fmt(bias[j]) for j in indices[head:]]
    theta_row = " & ".join(theta_items)
    bias_row = " & ".join(bias_items)
    return rf"$$\begin{{aligned}}\Theta&=\begin{{bmatrix}}{theta_row}\end{{bmatrix}}\in\mathbb{{R}}^{{1\times {K_local}}}\\[5pt]\boldsymbol{{\theta}}_0&=\begin{{bmatrix}}{bias_row}\end{{bmatrix}}\in\mathbb{{R}}^{{{K_local}}}\end{{aligned}}$$"

def _z_numeric_expr_univar(Theta, class_idx, dec):
    def num(v):
        return coefficient_text(v, dec)

    theta_1k = num(Theta[0, class_idx])
    theta_0k = num(Theta[1, class_idx])
    return rf"\left({theta_0k}\right)+\left({theta_1k}\right)x_1"

def _linked_term(expression, probability_link):
    return rf"\sigma\!\left({expression}\right)" if probability_link == "ovr" else rf"e^{{{expression}}}"


def _denom_three_terms_tex(Theta, K_local, dec, probability_link):
    z1 = _z_numeric_expr_univar(Theta, 0, dec=dec)
    if K_local == 1:
        return _linked_term(z1, probability_link)

    if K_local == 2:
        z2 = _z_numeric_expr_univar(Theta, 1, dec=dec)
        return rf"{_linked_term(z1, probability_link)} + {_linked_term(z2, probability_link)}"

    if K_local == 3:
        z2 = _z_numeric_expr_univar(Theta, 1, dec=dec)
        z3 = _z_numeric_expr_univar(Theta, 2, dec=dec)
        return rf"{_linked_term(z1, probability_link)} + {_linked_term(z2, probability_link)} + {_linked_term(z3, probability_link)}"

    zK = _z_numeric_expr_univar(Theta, K_local - 1, dec=dec)
    return rf"{_linked_term(z1, probability_link)} + \cdots + {_linked_term(zK, probability_link)}"

def _score_examples_latex(w_hist, b_hist, t, dec):
    Theta = np.vstack([w_hist[t, 0], b_hist[t]])
    K_local = Theta.shape[1]
    first = rf"z_0(\mathbf{{x}})={_z_numeric_expr_univar(Theta, 0, dec)}"
    if K_local == 1:
        return rf"$${first}$$"
    last = rf"z_{{{K_local - 1}}}(\mathbf{{x}})={_z_numeric_expr_univar(Theta, K_local - 1, dec)}"
    separator = r"\quad\cdots\quad " if K_local > 2 else r"\qquad "
    return rf"$${first}{separator}{last}$$"

def _probability_latex(w_hist, b_hist, t, class_index, dec, probability_link):
    Theta = np.vstack([w_hist[t, 0], b_hist[t]])
    K_local = Theta.shape[1]
    k = max(0, min(int(class_index), K_local - 1))
    numerator = _linked_term(_z_numeric_expr_univar(Theta, k, dec), probability_link)
    denominator = _denom_three_terms_tex(Theta, K_local, dec, probability_link)
    return rf"$$\hat{{p}}(Y=c_{{{k}}}\mid\mathbf{{x}})=\frac{{{numerator}}}{{{denominator}}}$$"

def _vertical_dots_latex():
    return r"$$\vdots$$"

_LEGEND_SYMBOL_PX = 64  # line sample, padding, and border of a legend entry
_LEGEND_CHAR_PX = 7.2  # per character of a 12 px legend label
_METRIC_CHAR_PX = 7.0  # per character of a 12 px metric line (bold name, digits)
_METRIC_PAD_PX = 24  # border, padding, and the gap from the panel edge


def build_multiclass_1d_logistic_figure(
    x1,
    y,
    w_hist,
    b_hist,
    *,
    p_curves_hist=None,
    x1_grid=None,
    loss_hist=None,
    metrics_hist=None,
    show_loss=True,
    classes=None,
    show_class_labels=False,
    history_kind="iterative",
    title=None,
    strict_loss=False,
    dec=3,
    example_class=0,
    max_theta_cols=8,
    frame_duration=80,
    probability_link="softmax",
    theme=None,
    feature_names=None,
):
    """Internal method to build build_multiclass_1d_logistic_figure.

    ``feature_names`` are the canonical transformed features when the model is
    linear in ``u = φ(x_1)``; curves stay in raw ``x_1`` and the scores, matrix,
    and probabilities are written in ``u`` with ``Θ ∈ ℝ^{D×K}``.
    """
    transformed_names = list(feature_names) if feature_names is not None and len(feature_names) > 1 else None
    x1 = np.asarray(x1).ravel()
    y = np.asarray(y).ravel()

    w_hist = np.asarray(w_hist, dtype=float)  # (T, 1, K), or (T, D, K) in transformed features
    b_hist = np.asarray(b_hist, dtype=float)  # (T, K)

    expected_rows = len(transformed_names) if transformed_names is not None else 1
    if w_hist.ndim != 3 or w_hist.shape[1] != expected_rows:
        raise ValueError(f"For multiclass 1D, w_hist must have shape (steps, {expected_rows}, K).")
    if transformed_names is not None and p_curves_hist is None:
        raise ValueError("Transformed-feature multiclass 1D figures need p_curves_hist from the estimator.")
    if b_hist.ndim != 2:
        raise ValueError("For multiclass 1D, b_hist must have shape (steps, K).")
    if w_hist.shape[0] != b_hist.shape[0] or w_hist.shape[2] != b_hist.shape[1]:
        raise ValueError("w_hist and b_hist shapes are inconsistent.")

    steps_n = int(w_hist.shape[0])
    K = int(w_hist.shape[2])
    classes = np.arange(K) if classes is None else np.asarray(classes).ravel()
    if classes.size != K:
        raise ValueError("classes must contain one fitted label per probability column.")

    if title is None:
        title = f"Multiclass Logistic Regression (K={K}, d=1)"

    if p_curves_hist is not None:
        p_curves_hist = np.asarray(p_curves_hist, dtype=float)
        if x1_grid is None:
            raise ValueError("If p_curves_hist is provided, x1_grid must be provided.")
        x1_grid = np.asarray(x1_grid, dtype=float).ravel()

        if p_curves_hist.ndim != 3:
            raise ValueError("p_curves_hist must have shape (steps, grid_points, K).")
        if p_curves_hist.shape != (steps_n, x1_grid.size, K):
            raise ValueError("p_curves_hist shape mismatch with steps/x1_grid/K.")

        def p_curves(t):
            return p_curves_hist[t]

    else:
        x_min, x_max = float(x1.min()), float(x1.max())
        x1_grid = np.linspace(x_min, x_max, 350)

        def p_curves(t):
            Zg = x1_grid.reshape(-1, 1) @ w_hist[t] + b_hist[t].reshape(1, -1)
            return multiclass_probabilities(Zg, probability_link)

    if show_loss:
        if loss_hist is None:
            raise ValueError("show_loss=True requires loss_hist.")
        loss_hist = np.asarray(loss_hist, dtype=float).ravel()
        if loss_hist.size != steps_n:
            raise ValueError("loss_hist must match steps.")
    if show_loss:
        cols = 2
        rows = 2
        column_widths = [0.68, 0.32]
        specs = [[{"type": "xy"}, {"type": "xy"}], [{"type": "xy"}, {"type": "xy"}]]
        X_TEXT = 0.27
        X_VDOTS = 0.328
    else:
        cols = 2
        rows = 1
        column_widths = [0.68, 0.32]
        specs = [[{"type": "xy"}, {"type": "xy"}]]
        X_TEXT = 0.27
        X_VDOTS = 0.328

    ep = np.arange(steps_n)
    ep_list = ep.tolist()
    if show_loss:
        loss_hist_list = loss_hist.tolist()

    kwargs_subplots = dict(
        rows=rows, cols=cols,
        column_widths=column_widths,
        horizontal_spacing=0.06,
        specs=specs,
    )
    if show_loss:
        kwargs_subplots["row_heights"] = [0.55, 0.45]
        kwargs_subplots["vertical_spacing"] = 0.18

    fig = make_subplots(**kwargs_subplots)

    Pg0 = p_curves(0)
    for k in range(K):
        fig.add_trace(
            go.Scatter(
                x=x1_grid,
                y=Pg0[:, k],
                mode="lines",
                # A class label goes on its own line, so the legend beside the panel stays narrow.
                name=(f"p(class {k})<br>{classes[k]}" if show_class_labels else f"p(class {k})"),
                line=dict(width=4),
                legendgroup="curves" if show_loss else None,
            ),
            row=1, col=2,
        )

    if show_loss:
        fig.add_trace(
            go.Scatter(
                x=[step if i == 0 else None for i, step in enumerate(ep_list)],
                y=[val if i == 0 else None for i, val in enumerate(loss_hist_list)],
                mode="lines",
                name="Log-loss",
                line=dict(width=3),
                legendgroup="loss",
                showlegend=True,
            ),
            row=2, col=2,
        )

    def metrics_annotations(t):
        if metrics_hist is None:
            return []
        lines = []
        items = list(metrics_hist.items())[:3]
        for name, hist in items:
            fmt = ".6f" if name.lower() in ("log-loss", "loss") else ".4f"
            lines.append(f"<b>{name}</b>: {hist[t]:{fmt}}")

        # One metric per line in the right column, above the class legend and
        # left-aligned with it: a single long line reached back over the
        # formula rows on narrow canvases.
        return [dict(
            x=1.01, y=1.03, xref="paper", yref="y2 domain",
            text="<br>".join(lines), showarrow=False, align="left",
            xanchor="left", yanchor="bottom", font=dict(size=12, color="black"),
            bgcolor="rgba(255, 255, 255, 0.8)", bordercolor="black", borderwidth=1, borderpad=5
        )]

    def make_annotations(t):
        if transformed_names is not None:
            definition = multiclass_link_latex(probability_link, K)
            if probability_link == "ovr":
                link, probability = definition.split(r",\qquad ", 1)
                definition = rf"{probability},\quad {link}"
            W_t, b_t = np.asarray(w_hist[t], dtype=float), np.asarray(b_hist[t], dtype=float)
            texts = {
                "row1": transformed_row1_latex(transformed_names, K),
                "parameters": transformed_parameters_latex(W_t, b_t, max_theta_cols, dec),
                "row3": transformed_row3_latex(transformed_names, K, definition),
                "scores": transformed_scores_latex(W_t, b_t, transformed_names, dec),
                "first": transformed_probability_latex(0, K, probability_link),
                "last": transformed_probability_latex(K - 1, K, probability_link),
            }
        else:
            texts = {
                "row1": _row1_formula_latex(K),
                "parameters": _theta_matrix_latex_math_style(w_hist, b_hist, t, max_theta_cols, dec),
                "row3": _row3_formula_latex(K, probability_link),
                "scores": _score_examples_latex(w_hist, b_hist, t, dec),
                "first": _probability_latex(w_hist, b_hist, t, 0, dec, probability_link),
                "last": _probability_latex(w_hist, b_hist, t, K - 1, dec, probability_link),
            }
        base_ann = [
            # Keep the vector definition aligned with the mathematical panel
            # instead of centering it toward the probability charts.
            dict(x=0.33, y=1.05, xref="paper", yref="paper", text=texts["row1"], showarrow=False, xanchor="center", yanchor="top", font=dict(size=16, color="white")),
            dict(x=X_TEXT, y=0.82, xref="paper", yref="paper", text=texts["parameters"], showarrow=False, xanchor="center", yanchor="middle", font=dict(size=16, color="white")),
            dict(x=X_TEXT, y=0.62, xref="paper", yref="paper", text=texts["row3"], showarrow=False, xanchor="center", yanchor="top", font=dict(size=16, color="white")),
            dict(x=X_TEXT, y=0.44, xref="paper", yref="paper", text=texts["scores"], showarrow=False, xanchor="center", yanchor="top", font=dict(size=MULTICLASS_PROBABILITY_FONT_SIZE, color="white")),
            dict(x=X_TEXT, y=0.35, xref="paper", yref="paper", text=texts["first"], showarrow=False, xanchor="center", yanchor="top", font=dict(size=MULTICLASS_PROBABILITY_FONT_SIZE, color="white")),
            dict(x=X_VDOTS, y=0.22, xref="paper", yref="paper", text=_vertical_dots_latex(), showarrow=False, xanchor="center", yanchor="middle", font=dict(size=MULTICLASS_ELLIPSIS_FONT_SIZE, color="white")),
            dict(x=X_TEXT, y=0.14, xref="paper", yref="paper", text=texts["last"], showarrow=False, xanchor="center", yanchor="top", font=dict(size=MULTICLASS_PROBABILITY_FONT_SIZE, color="white")),
        ]

        base_ann.append(
            dict(x=0.5, y=0.98, xref="x2 domain", yref="y2 domain", text="<b>Probability</b>", showarrow=False, xanchor="center", yanchor="top", font=dict(size=14, color="white"))
        )

        if show_loss:
            base_ann.append(
                dict(x=0.5, y=0.98, xref="x4 domain", yref="y4 domain", text="<b>Log-loss</b>", showarrow=False, xanchor="center", yanchor="top", font=dict(size=14, color="white"))
            )

        return base_ann + metrics_annotations(t)

    frames = []
    for t in range(steps_n):
        Pg = p_curves(t)
        curve_updates = [go.Scatter(x=x1_grid, y=Pg[:, k]) for k in range(K)]

        if show_loss:
            loss_update = go.Scatter(
                x=[step if i <= t else None for i, step in enumerate(ep_list)],
                y=[val if i <= t else None for i, val in enumerate(loss_hist_list)]
            )
            frame_data = curve_updates + [loss_update]
            traces = list(range(0, K + 1))
        else:
            frame_data = curve_updates
            traces = list(range(0, K))

        frames.append(
            go.Frame(
                name=str(t),
                data=frame_data,
                traces=traces,
                layout=go.Layout(annotations=make_annotations(t)),
            )
        )
    fig.frames = frames

    if show_loss:
        loss_min, loss_max = float(loss_hist.min()), float(loss_hist.max())
        loss_pad = 0.08 * ((loss_max - loss_min) + 1e-9)

    layout_kwargs = get_base_layout(title=title, margin_t=110, theme=theme)
    # Across the frames the probability curves sweep the whole panel, so no
    # spot inside it stays free: the class legend sits outside, to the right of
    # the panel and level with its top, in a right margin wide enough for it.
    longest = max(len(line) for trace in fig.data[:K] for line in str(trace.name or "").split("<br>"))
    # The metrics block shares that column, one metric per line.
    metric_lines = [
        re.sub(r"<[^>]+>", "", line)
        for annotation in metrics_annotations(0)
        for line in str(annotation["text"]).split("<br>")
    ]
    metric_px = max((_METRIC_CHAR_PX * len(line) + _METRIC_PAD_PX for line in metric_lines), default=0)
    layout_kwargs["margin"] = {
        **layout_kwargs["margin"],
        "r": max(
            int(layout_kwargs["margin"].get("r", 30)),
            int(_LEGEND_SYMBOL_PX + _LEGEND_CHAR_PX * longest),
            int(metric_px),
        ),
    }
    # Level with the top of the probability panel (set below, once its domain is final).
    class_legend = dict(
        orientation="v",
        **get_legend_props(x=1.01, y=1.0, yanchor="top", xanchor="left", theme=theme),
    )
    if show_loss:
        fig.update_layout(
            **layout_kwargs,
            legend=class_legend,
            legend2=dict(orientation="v", **get_legend_props(x=1.05, y=0.30, yanchor="top", xanchor="right", theme=theme)),
            sliders=get_sliders(steps_n, theme=theme),
            updatemenus=get_updatemenus(frame_duration, y=MULTICLASS_MENU_Y, theme=theme),
            annotations=make_annotations(0),
        )
        fig.data[K].update(legend="legend2")
    else:
        fig.update_layout(
            **layout_kwargs,
            legend=class_legend,
            sliders=get_sliders(steps_n, theme=theme),
            updatemenus=get_updatemenus(frame_duration, y=MULTICLASS_MENU_Y, theme=theme),
            annotations=make_annotations(0),
        )

    fig.update_xaxes(visible=False, row=1, col=1, range=[0, 1])
    fig.update_yaxes(visible=False, row=1, col=1, range=[0, 1])
    if show_loss:
        fig.update_xaxes(visible=False, row=2, col=1, range=[0, 1])
        fig.update_yaxes(visible=False, row=2, col=1, range=[0, 1])

    fig.update_xaxes(title=r"$x$$", title_standoff=4, row=1, col=2)

    if show_loss:
        fig.update_yaxes(range=[-0.02, 1.02], row=1, col=2)
        fig.update_xaxes(title="Step", range=[0, steps_n - 1], row=2, col=2)
        fig.update_yaxes(range=[loss_min - loss_pad, loss_max + loss_pad], row=2, col=2)
    else:
        fig.update_yaxes(range=[-0.02, 1.02], domain=[0.15, 0.85], row=1, col=2)
    fig.layout.legend.y = float(fig.layout.yaxis2.domain[1])

    return _with_fixed_height(fig)

__all__ = ["build_multiclass_1d_logistic_figure"]
