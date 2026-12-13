"""Multiclass logistic-regression (2D) figure builder."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ...utils.probability import multiclass_link_latex
from ..compact import surface_values
from ..feature_terms import coefficient_text
from ..theme import (
    get_base_layout,
    get_legend_props,
    get_sliders,
    get_updatemenus,
    loss_line_style,
)
from ._math_layout import (
    MULTICLASS_ELLIPSIS_FONT_SIZE,
    MULTICLASS_MENU_Y,
    MULTICLASS_PROBABILITY_FONT_SIZE,
    _with_fixed_height,
    compact_probability_fraction_latex,
    transformed_parameters_latex,
    transformed_probability_latex,
    transformed_row1_latex,
    transformed_row3_latex,
    transformed_scores_latex,
)


def _row1_formula_latex_2d(K):
    return rf"$$\mathbf{{z}}=\Theta^\top\mathbf{{x}}+\boldsymbol{{\theta}}_0,\quad \mathbf{{x}}=(x_1,x_2)\in\mathbb{{R}}^2,\quad \Theta\in\mathbb{{R}}^{{2\times {K}}},\quad \boldsymbol{{\theta}}_0\in\mathbb{{R}}^{{{K}}},\quad K={K}$$"

def _row3_formula_latex_2d(K, probability_link):
    definition = multiclass_link_latex(probability_link, K)
    if probability_link == "ovr":
        link, probability = definition.split(r",\qquad ", 1)
        definition = rf"{probability},\quad {link}"
    return rf"$${definition},\quad z_k(\mathbf{{x}})=\theta_{{0,k}}+\theta_{{1,k}}x_1+\theta_{{2,k}}x_2,\quad k=0,\ldots,{K - 1}$$"

def _parameter_latex_math_style_2d(w_hist, b_hist, t, max_elems, dec):
    Theta = np.vstack([w_hist[t, 0], w_hist[t, 1], b_hist[t]])
    K_local = Theta.shape[1]

    def fmt(v):
        return rf"{v:.{dec}f}"

    if K_local <= max_elems:
        row1 = " & ".join(fmt(Theta[0, j]) for j in range(K_local))
        row2 = " & ".join(fmt(Theta[1, j]) for j in range(K_local))
        row3 = " & ".join(fmt(Theta[2, j]) for j in range(K_local))
        cols_spec = "c" * K_local
        matrix = r"\left[\begin{array}{" + cols_spec + r"}" + row1 + r"\\" + row2 + r"\end{array}\right]"
        bias = rf"\begin{{bmatrix}}{row3}\end{{bmatrix}}"
        return (
            rf"$$\begin{{aligned}}\Theta&={matrix}\in\mathbb{{R}}^{{2\times {K_local}}}\\[5pt]"
            rf"\boldsymbol{{\theta}}_0&={bias}\in\mathbb{{R}}^{{{K_local}}}\end{{aligned}}$$"
        )
    head = (max_elems - 1) // 2
    tail = (max_elems - 1) - head
    head_idx = list(range(head))
    tail_idx = list(range(K_local - tail, K_local))
    row1_items = [fmt(Theta[0, j]) for j in head_idx] + [r"\cdots"] + [fmt(Theta[0, j]) for j in tail_idx]
    row2_items = [fmt(Theta[1, j]) for j in head_idx] + [r"\cdots"] + [fmt(Theta[1, j]) for j in tail_idx]
    row3_items = [fmt(Theta[2, j]) for j in head_idx] + [r"\cdots"] + [fmt(Theta[2, j]) for j in tail_idx]
    row1 = " & ".join(row1_items)
    row2 = " & ".join(row2_items)
    row3 = " & ".join(row3_items)
    cols_spec = "c" * max_elems
    matrix = r"\left[\begin{array}{" + cols_spec + r"}" + row1 + r"\\" + row2 + r"\end{array}\right]"
    bias = rf"\begin{{bmatrix}}{row3}\end{{bmatrix}}"
    return (
        rf"$$\begin{{aligned}}\Theta&={matrix}\in\mathbb{{R}}^{{2\times {K_local}}}\\[5pt]"
        rf"\boldsymbol{{\theta}}_0&={bias}\in\mathbb{{R}}^{{{K_local}}}\end{{aligned}}$$"
    )

def _z_numeric_expr_bivar(Theta, class_idx, dec):
    def num(v):
        return coefficient_text(v, dec)

    return rf"\left({num(Theta[2, class_idx])}\right)+\left({num(Theta[0, class_idx])}\right)x_1+\left({num(Theta[1, class_idx])}\right)x_2"

def _linked_term_2d(expression, probability_link):
    return rf"\sigma\!\left({expression}\right)" if probability_link == "ovr" else rf"e^{{{expression}}}"


def _denom_three_terms_tex_2d(Theta, K_local, dec, probability_link):
    z1 = _z_numeric_expr_bivar(Theta, 0, dec=dec)
    if K_local == 1:
        return _linked_term_2d(z1, probability_link)

    if K_local == 2:
        z2 = _z_numeric_expr_bivar(Theta, 1, dec=dec)
        return rf"{_linked_term_2d(z1, probability_link)} + {_linked_term_2d(z2, probability_link)}"

    if K_local == 3:
        z2 = _z_numeric_expr_bivar(Theta, 1, dec=dec)
        z3 = _z_numeric_expr_bivar(Theta, 2, dec=dec)
        return rf"{_linked_term_2d(z1, probability_link)} + {_linked_term_2d(z2, probability_link)} + {_linked_term_2d(z3, probability_link)}"

    zK = _z_numeric_expr_bivar(Theta, K_local - 1, dec=dec)
    return rf"{_linked_term_2d(z1, probability_link)} + \cdots + {_linked_term_2d(zK, probability_link)}"

def _score_examples_latex_2d(w_hist, b_hist, t, dec, probability_link):
    Theta = np.vstack([w_hist[t, 0], w_hist[t, 1], b_hist[t]])
    K_local = Theta.shape[1]
    first = rf"z_0(\mathbf{{x}})={_z_numeric_expr_bivar(Theta, 0, dec)}"
    if K_local == 1:
        return rf"$${first}$$"
    last = rf"z_{{{K_local - 1}}}(\mathbf{{x}})={_z_numeric_expr_bivar(Theta, K_local - 1, dec)}"
    if K_local > 2:
        separator = r"\;\cdots\; "
    else:
        separator = r"\qquad "
    return rf"$${first}{separator}{last}$$"


def _probability_latex_2d(w_hist, b_hist, t, class_index, dec, probability_link, compact=False):
    Theta = np.vstack([w_hist[t, 0], w_hist[t, 1], b_hist[t]])
    K_local = Theta.shape[1]
    k = max(0, min(int(class_index), K_local - 1))
    z_k = _z_numeric_expr_bivar(Theta, k, dec=dec)
    if compact:
        probability = compact_probability_fraction_latex(k, K_local, probability_link)
    else:
        numerator = _linked_term_2d(z_k, probability_link)
        denominator = _denom_three_terms_tex_2d(Theta, K_local, dec, probability_link)
        probability = rf"\frac{{{numerator}}}{{{denominator}}}"
    return rf"$$\hat{{p}}(Y=c_{{{k}}}\mid\mathbf{{x}})={probability}$$"

def _vertical_dots_latex_2d():
    return r"$$\vdots$$"


# Region colours follow the hues of the classic surface colour scales
# (Blues, Reds, Greens, Oranges, Purples, Greys, YlGnBu, YlOrRd).
REGION_COLORS = (
    (66, 133, 244), (229, 57, 53), (67, 160, 71), (251, 140, 0),
    (142, 68, 173), (144, 148, 151), (38, 166, 154), (253, 216, 53),
)


def _class_margin(probabilities, k):
    """``p̂_k − max_{j≠k} p̂_j`` on a grid of shape ``(h, w, K)``; positive where class k wins."""
    probabilities = np.asarray(probabilities, dtype=float)
    others = np.delete(probabilities, k, axis=-1)
    return probabilities[..., k] - others.max(axis=-1)


def _region_colorscale(rgb):
    """Transparent at a zero margin (the boundary), strongest at margin one."""
    r, g, b = rgb
    return [[0.0, f"rgba({r},{g},{b},0.0)"], [0.15, f"rgba({r},{g},{b},0.2)"], [1.0, f"rgba({r},{g},{b},0.6)"]]


def _class_step_colorscale(K):
    """Discrete class colours for points coloured by class index 0..K-1."""
    if K == 1:
        r, g, b = REGION_COLORS[0]
        return [[0.0, f"rgb({r},{g},{b})"], [1.0, f"rgb({r},{g},{b})"]]
    scale = []
    for k in range(K):
        r, g, b = REGION_COLORS[k % len(REGION_COLORS)]
        scale += [[k / K, f"rgb({r},{g},{b})"], [(k + 1) / K, f"rgb({r},{g},{b})"]]
    return scale


def build_multiclass_2d_logistic_figure(
    x1,
    x2,
    y,
    w_hist,
    b_hist,
    *,
    p_surfaces_hist=None,
    X1g=None,
    X2g=None,
    loss_hist=None,
    metrics_hist=None,
    show_loss=False,
    classes=None,
    show_class_labels=False,
    history_kind="iterative",
    title=None,
    strict_loss=False,
    dec=3,
    example_class=0,
    frame_duration=80,
    max_theta_cols=8,
    probability_link="softmax",
    theme=None,
    size="default",
    feature_names=None,
    probability_view="surfaces",
):
    """Build the 2D multiclass logistic-regression probability surfaces.

    ``feature_names`` are the canonical transformed features when the model is
    linear in ``u = φ(x)``; surfaces stay in raw ``(x_1, x_2)`` and every score,
    matrix, and probability is written in ``u`` with ``Θ ∈ ℝ^{D×K}``.

    ``probability_view="surfaces"`` (the classic view) draws one 3D probability
    surface per class. ``"regions"`` draws the same probabilities from above:
    each class colours the inputs where it wins the argmax, with opacity
    growing with its margin ``p̂_k − max_{j≠k} p̂_j``, and a line marks every
    decision boundary (margin zero).
    """
    if probability_view not in {"surfaces", "regions"}:
        raise ValueError("probability_view must be 'surfaces' or 'regions'.")
    regions = probability_view == "regions"
    transformed_names = (
        list(feature_names)
        if feature_names is not None and [str(n) for n in feature_names] != ["x_1", "x_2"]
        else None
    )
    # On the 820 px compact canvas the one-line score row would reach the 3D
    # scene; a slightly smaller type keeps it inside the math column.
    score_font_size = 11 if size == "compact" else MULTICLASS_PROBABILITY_FONT_SIZE
    x1 = np.asarray(x1).ravel()
    x2 = np.asarray(x2).ravel()
    y = np.asarray(y).ravel()

    if p_surfaces_hist is None or X1g is None or X2g is None:
        raise ValueError("p_surfaces_hist, X1g, X2g are required for multiclass 2D.")

    p_surfaces_hist = np.asarray(p_surfaces_hist, dtype=float)
    X1g = np.asarray(X1g, dtype=float)
    X2g = np.asarray(X2g, dtype=float)

    steps_n, h, w, K = p_surfaces_hist.shape
    classes = np.arange(K) if classes is None else np.asarray(classes).ravel()
    if classes.size != K:
        raise ValueError("classes must contain one fitted label per probability surface.")
    y_indices = np.full(y.shape, -1, dtype=int)
    for class_index, class_label in enumerate(classes):
        y_indices[y == class_label] = class_index
    if np.any(y_indices < 0):
        raise ValueError("y contains labels absent from classes.")

    if title is None:
        title = f"Multiclass Logistic Regression (K={K}, d=2)"

    if show_loss:
        if loss_hist is None:
            raise ValueError("show_loss=True requires loss_hist.")
        loss_hist = np.asarray(loss_hist, dtype=float).ravel()
        if loss_hist.size != steps_n:
            raise ValueError("loss_hist must match steps.")

    step_axis = np.arange(steps_n)
    margin_t = 110

    if show_loss:
        cols = 2
        rows = 2
        column_widths = [0.68, 0.32]
        specs = [[{"type": "xy"}, {"type": "xy" if regions else "scene"}], [{"type": "xy"}, {"type": "xy"}]]
        X_TEXT = 0.28
    else:
        cols = 2
        rows = 1
        column_widths = [0.68, 0.32]
        specs = [[{"type": "xy"}, {"type": "xy" if regions else "scene"}]]
        X_TEXT = 0.28

    x1_min, x1_max = float(np.min(X1g)), float(np.max(X1g))
    x2_min, x2_max = float(np.min(X2g)), float(np.max(X2g))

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

    def _pad(lo, hi, frac=0.10):
        span = (hi - lo) + 1e-9
        return [lo - frac * span, hi + frac * span]

    x1_range = _pad(x1_min, x1_max)
    x2_range = _pad(x2_min, x2_max)
    y_range = [-0.05, 1.05]

    CAMERA = dict(eye=dict(x=1.55, y=1.55, z=1.15))

    if show_loss:
        lmin, lmax = float(loss_hist.min()), float(loss_hist.max())
        lpad = 0.10 * (lmax - lmin + 1e-9)

    def metrics_annotations(t):
        if metrics_hist is None:
            return []
        lines = []
        items = list(metrics_hist.items())[:3]
        for name, hist in items:
            fmt = ".6f" if name.lower() in ("log-loss", "loss") else ".4f"
            lines.append(f"<b>{name}</b>: {hist[t]:{fmt}}")

        return [dict(
            x=1.05, y=1.05, xref="paper", yref="paper",
            text="    |    ".join(lines), showarrow=False,
            xanchor="right", yanchor="bottom", font=dict(size=12, color="black"),
            bgcolor="rgba(255, 255, 255, 0.8)", bordercolor="black", borderwidth=1, borderpad=5
        )]

    def make_annotations(t):
        parameters = _parameter_latex_math_style_2d(w_hist, b_hist, t, max_theta_cols, dec)
        equation_x = 0.30
        is_ovr = probability_link == "ovr"
        generic_equation_x = 0.275 if is_ovr else equation_x
        dots_x = 0.308 if is_ovr else 0.358
        # Normalized OvR repeats a long sigmoid score once per denominator
        # term.  The generic row already defines q_k = sigma(z_k), so use the
        # exact indexed fraction here and preserve the same 13 px LaTeX scale
        # used by the softmax view.  This keeps estimator history from changing
        # the visual hierarchy or spilling into the loss subplot.
        compact_fractions = probability_link == "ovr" or (show_loss and K > 3)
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
                "row1": _row1_formula_latex_2d(K),
                "parameters": parameters,
                "row3": _row3_formula_latex_2d(K, probability_link),
                "scores": _score_examples_latex_2d(w_hist, b_hist, t, dec, probability_link),
                "first": _probability_latex_2d(w_hist, b_hist, t, 0, dec, probability_link, compact=compact_fractions),
                "last": _probability_latex_2d(
                    w_hist, b_hist, t, K - 1, dec, probability_link, compact=compact_fractions
                ),
            }
        base_ann = [
            dict(x=0.31, y=1.05, xref="paper", yref="paper", text=texts["row1"], showarrow=False, xanchor="center", yanchor="top", font=dict(size=16, color="white")),
            dict(x=X_TEXT, y=0.82, xref="paper", yref="paper", text=texts["parameters"], showarrow=False, xanchor="center", yanchor="middle", font=dict(size=16, color="white")),
            dict(x=generic_equation_x, y=0.62, xref="paper", yref="paper", text=texts["row3"], showarrow=False, xanchor="center", yanchor="top", font=dict(size=16, color="white")),
            dict(x=equation_x, y=0.44, xref="paper", yref="paper", text=texts["scores"], showarrow=False, xanchor="center", yanchor="top", font=dict(size=score_font_size, color="white")),
            dict(x=equation_x, y=0.35, xref="paper", yref="paper", text=texts["first"], showarrow=False, xanchor="center", yanchor="top", font=dict(size=MULTICLASS_PROBABILITY_FONT_SIZE, color="white")),
            dict(x=dots_x, y=0.22, xref="paper", yref="paper", text=_vertical_dots_latex_2d(), showarrow=False, xanchor="center", yanchor="middle", font=dict(size=MULTICLASS_ELLIPSIS_FONT_SIZE, color="white")),
            dict(x=equation_x, y=0.14, xref="paper", yref="paper", text=texts["last"], showarrow=False, xanchor="center", yanchor="top", font=dict(size=MULTICLASS_PROBABILITY_FONT_SIZE, color="white")),
        ]

        base_ann.append(
            dict(x=0.835, y=1.00, xref="paper", yref="paper", text="<b>Most probable class</b>" if regions else "<b>Probability</b>", showarrow=False, xanchor="center", yanchor="top", font=dict(size=14, color="white"))
        )

        if show_loss:
            # The hidden lower-left panel: x2 beside a 3D scene, x3 when the
            # regions panel is itself a cartesian subplot.
            lower_left = "3" if regions else "2"
            base_ann.append(
                dict(x=-0.05, y=0.0, xref=f"x{lower_left} domain", yref=f"y{lower_left} domain", text="<b>Log-loss</b>", showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=12, color="white"))
            )

        return base_ann + metrics_annotations(t)

    # colorscales for surfaces
    colorscales = ["Blues", "Reds", "Greens", "Oranges", "Purples", "Greys", "YlGnBu", "YlOrRd"]

    # Add Data
    scatter = go.Scatter3d(
        x=x1,
        y=x2,
        z=np.zeros_like(x1) - 0.02,
        mode="markers",
        name="Data",
        marker=dict(size=4, color=y_indices, colorscale="Jet", opacity=0.8, showscale=False),
        customdata=np.asarray(y, dtype=str),
        hovertemplate=(
            "<b>Data</b><br>x1: %{x}<br>x2: %{y}<br>Class: %{customdata}<extra></extra>"
            if show_class_labels
            else "<b>Data</b><br>x1: %{x}<br>x2: %{y}<br>Class index: %{marker.color}<extra></extra>"
        ),
        showlegend=False,
    )
    if regions:
        scatter = go.Scatter(
            x=x1,
            y=x2,
            mode="markers",
            name="Data",
            marker=dict(
                size=7,
                color=y_indices,
                colorscale=_class_step_colorscale(K),
                cmin=-0.5,
                cmax=K - 0.5,
                # A dark rim keeps every point visible on its own class colour;
                # a misclassified point shows a different colour from its region.
                line=dict(color="rgba(15,18,30,0.9)", width=1.2),
                showscale=False,
            ),
            customdata=np.asarray(y, dtype=str),
            hovertemplate=scatter.hovertemplate,
            showlegend=False,
        )
    fig.add_trace(scatter, row=1, col=2)

    for k in range(K):
        if regions:
            fig.add_trace(
                go.Contour(
                    x=X1g[0, :],
                    y=X2g[:, 0],
                    z=surface_values(_class_margin(p_surfaces_hist[0], k)),
                    name=(f"Class {k} - {classes[k]}" if show_class_labels else f"Class {k}"),
                    zmin=0.0,
                    zmax=1.0,
                    colorscale=_region_colorscale(REGION_COLORS[k % len(REGION_COLORS)]),
                    contours=dict(start=0.0, end=0.0, size=1.0, coloring="heatmap", showlines=True),
                    line=dict(color="rgba(255,255,255,0.9)", width=2),
                    showscale=False,
                    showlegend=True,
                    legendgroup=f"class_{k}",
                    hoverinfo="skip",
                ),
                row=1,
                col=2,
            )
            continue
        cs = colorscales[k % len(colorscales)]
        surf = go.Surface(
            x=surface_values(X1g),
            y=surface_values(X2g),
            z=surface_values(p_surfaces_hist[0, :, :, k]),
            name=(f"Class {k} - {classes[k]}" if show_class_labels else f"Class {k}"),
            colorscale=cs,
            opacity=0.65,
            showscale=False,
            showlegend=True,
            legendgroup=f"class_{k}",
        )
        if show_loss:
            fig.add_trace(surf, row=1, col=2)
        else:
            fig.add_trace(surf, row=1, col=2)

    if show_loss:
        step_axis_list = step_axis.tolist()
        loss_hist_list = loss_hist.tolist()
        fig.add_trace(
            go.Scatter(
                x=[step if i == 0 else None for i, step in enumerate(step_axis_list)],
                y=[val if i == 0 else None for i, val in enumerate(loss_hist_list)],
                mode="lines",
                name="Log-loss",
                line=loss_line_style(theme=theme),
                showlegend=False,
            ),
            row=2, col=2,
        )

    frames = []
    for t in range(steps_n):
        # The data points never move: frames update only the probability
        # surfaces (and the loss line), and only their z values.
        if regions:
            frame_data = [go.Contour(z=surface_values(_class_margin(p_surfaces_hist[t], k))) for k in range(K)]
        else:
            frame_data = [go.Surface(z=surface_values(p_surfaces_hist[t, :, :, k])) for k in range(K)]

        if show_loss:
            frame_data.append(
                go.Scatter(
                    x=[step if i <= t else None for i, step in enumerate(step_axis_list)],
                    y=[val if i <= t else None for i, val in enumerate(loss_hist_list)],
                )
            )
            traces = list(range(1, K + 2))
        else:
            traces = list(range(1, K + 1))

        frames.append(
            go.Frame(
                name=str(t),
                data=frame_data,
                traces=traces,
                layout=go.Layout(
                    annotations=make_annotations(t),
                ),
            )
        )
    fig.frames = frames

    layout_kwargs = get_base_layout(title=title, margin_t=margin_t, theme=theme)
    fig.update_layout(
        **layout_kwargs,
        annotations=make_annotations(0),
        legend=dict(orientation="v", **get_legend_props(x=1.05, y=0.85, yanchor="top", xanchor="right", theme=theme)),
        legend2=dict(orientation="v", **get_legend_props(x=1.05, y=0.30, yanchor="top", xanchor="right", theme=theme)),
        sliders=get_sliders(steps_n, theme=theme),
        updatemenus=get_updatemenus(frame_duration, y=MULTICLASS_MENU_Y, theme=theme),
    )

    if regions:
        # Below the panel title and left of the class legend.
        fig.update_xaxes(
            title=dict(text="x₁", font=dict(size=11)), tickfont=dict(size=10),
            range=[x1_min, x1_max], showgrid=False, zeroline=False, domain=[0.66, 0.88], row=1, col=2,
        )
        fig.update_yaxes(
            title=dict(text="x₂", font=dict(size=11)), tickfont=dict(size=10),
            range=[x2_min, x2_max], showgrid=False, zeroline=False, domain=[0.06, 0.93], row=1, col=2,
        )
    else:
        fig.update_layout(
            scene=dict(
                xaxis=dict(title=dict(text="x₁", font=dict(size=11)), tickfont=dict(size=10), range=x1_range),
                yaxis=dict(title=dict(text="x₂", font=dict(size=11)), tickfont=dict(size=10), range=x2_range),
                zaxis=dict(title=dict(text="p(y|x)", font=dict(size=11)), tickfont=dict(size=10), range=y_range),
                aspectmode="cube",
                camera=CAMERA,
            )
        )

    # Hide the first subplot axes so the mathematical panel uses the full area.
    fig.update_xaxes(visible=False, row=1, col=1, range=[0, 1])
    fig.update_yaxes(visible=False, row=1, col=1, range=[0, 1])
    if show_loss:
        fig.update_xaxes(visible=False, row=2, col=1, range=[0, 1])
        fig.update_yaxes(visible=False, row=2, col=1, range=[0, 1])

    if show_loss:
        fig.data[-1].update(legend="legend2")
        fig.update_xaxes(title="Step", range=[0, steps_n - 1], domain=[0.70, 1.0], row=2, col=2)
        fig.update_yaxes(range=[lmin - lpad, lmax + lpad], domain=[0.0, 0.30], row=2, col=2)
    if show_loss and regions:
        # The same column the short 3D scene uses, leaving the right edge to
        # the class legend.
        fig.update_xaxes(domain=[0.66, 0.86], row=1, col=2)
        fig.update_yaxes(domain=[0.42, 0.93], row=1, col=2)
        fig.update_layout(legend=dict(font=dict(size=10)))
    elif show_loss:
        # The short scene is limited by its height, so narrowing it costs little
        # and frees the right edge for the class legend, which otherwise
        # covered the surfaces. Smaller axis type keeps long feature names apart.
        small = dict(font=dict(size=10))
        fig.update_layout(
            scene=dict(
                domain=dict(x=[0.62, 0.86], y=[0.40, 1.0]),
                # In this small scene the x1/x2 tick numbers collided with long
                # feature names; the probability surfaces carry the meaning.
                xaxis=dict(title=small, showticklabels=False),
                yaxis=dict(title=small, showticklabels=False),
                zaxis=dict(title=small, tickfont=dict(size=9)),
                # A slightly farther camera keeps long axis titles inside the scene.
                camera=dict(eye=dict(x=1.9, y=1.9, z=1.4)),
            ),
            legend=dict(font=dict(size=10)),
        )

    return _with_fixed_height(fig)

__all__ = ["build_multiclass_2d_logistic_figure"]
