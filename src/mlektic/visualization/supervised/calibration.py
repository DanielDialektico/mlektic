r"""Probability calibration: the reliability diagram built one bin at a time.

A classifier is calibrated when, among the points it gives probability
:math:`p`, a fraction :math:`p` is positive.  The lesson bins the predicted
probabilities and walks through the bins: each adds one point of the
reliability curve (mean predicted probability against observed fraction of
positives) and its contribution to the expected calibration error
:math:`\mathrm{ECE}=\sum_b \frac{n_b}{n}\lvert \bar p_b-\bar y_b\rvert`.  The
right panel is the histogram of predicted probabilities with the current bin
highlighted.  The curve is the one ``sklearn.calibration.calibration_curve``
returns for the same bins.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import annotation_rows, finish_layout, fmt, record

CALIBRATION_META_KEY = "mlektic_calibration"
CURVE_COLOR = "#ab63fa"
GAP_COLOR = "#ef553b"
BAR_COLOR = "rgba(143,184,222,0.55)"
CURRENT_BAR_COLOR = "#ffd166"


def calibration_bins(probabilities: np.ndarray, positive: np.ndarray, n_bins: int, strategy: str) -> dict[str, Any]:
    """Bin edges and, per non-empty bin, its count, mean probability, and fraction of positives."""
    if strategy == "quantile":
        edges = np.percentile(probabilities, np.linspace(0.0, 1.0, n_bins + 1) * 100)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    # The same assignment as scikit-learn's calibration_curve: inner edges, right-closed searchsorted.
    index = np.searchsorted(edges[1:-1], probabilities)
    rows = []
    for b in range(len(edges) - 1):
        members = index == b
        count = int(members.sum())
        if count == 0:
            continue
        rows.append({
            "bin": b, "low": float(edges[b]), "high": float(edges[b + 1]), "count": count,
            "mean_probability": float(probabilities[members].mean()),
            "fraction_positive": float(positive[members].mean()),
        })
    return {"edges": edges, "index": index, "bins": rows}


def build_calibration_figure(
    probabilities: np.ndarray,
    positive: np.ndarray,
    *,
    n_bins: int,
    strategy: str,
    title: str,
    dec: int = 3,
    frame_duration: int = 700,
    theme: str | None = None,
) -> go.Figure:
    """The reliability curve growing bin by bin (left) and the probability histogram (right)."""
    binned = calibration_bins(probabilities, positive, n_bins, strategy)
    edges, rows = binned["edges"], binned["bins"]
    n = len(probabilities)
    xs = [r["mean_probability"] for r in rows]
    ys = [r["fraction_positive"] for r in rows]
    contributions = [r["count"] / n * abs(r["mean_probability"] - r["fraction_positive"]) for r in rows]
    running = np.cumsum(contributions).tolist()
    brier = float(np.mean((probabilities - positive) ** 2))
    counts = np.bincount(binned["index"], minlength=len(edges) - 1)
    centres = (edges[:-1] + edges[1:]) / 2
    widths = np.diff(edges)
    peak = float(counts.max())

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                             line=dict(color="rgba(200,200,200,0.7)", dash="dash"), hoverinfo="skip",
                             uid="CALIBRATION_DIAGONAL"))
    sizes = [8 + 14 * np.sqrt(r["count"] / peak) for r in rows]

    def left(t: int) -> list[go.Scatter]:
        r = rows[t]
        return [
            go.Scatter(x=[r["low"], r["high"], r["high"], r["low"], r["low"]], y=[0, 0, 1, 1, 0], mode="lines",
                       fill="toself", fillcolor="rgba(255,209,102,0.12)", line=dict(color="rgba(255,209,102,0.5)"),
                       name="Current bin", hoverinfo="skip", uid="CALIBRATION_BIN"),
            go.Scatter(x=[r["mean_probability"]] * 2, y=[r["mean_probability"], r["fraction_positive"]],
                       mode="lines", line=dict(color=GAP_COLOR, width=3), name="Gap |p̄ − ȳ|", hoverinfo="skip",
                       uid="CALIBRATION_GAP"),
            go.Scatter(x=xs[: t + 1], y=ys[: t + 1], mode="lines+markers", name="Reliability curve",
                       line=dict(color=CURVE_COLOR, width=2.5), marker=dict(size=sizes[: t + 1], color=CURVE_COLOR),
                       customdata=[[rows[s]["count"]] for s in range(t + 1)],
                       hovertemplate="mean predicted %{x:.3f}<br>observed %{y:.3f}<br>n=%{customdata[0]}<extra></extra>",
                       uid="CALIBRATION_CURVE"),
        ]

    def right(t: int) -> list[go.Bar]:
        current = rows[t]["bin"]
        return [go.Bar(x=centres, y=counts, width=widths * 0.96, name="Points per bin",
                       marker=dict(color=[CURRENT_BAR_COLOR if b == current else BAR_COLOR for b in range(len(counts))]),
                       xaxis="x2", yaxis="y2", hovertemplate="bin centre %{x:.3f}<br>%{y} points<extra></extra>",
                       uid="CALIBRATION_HISTOGRAM")]

    for trace in [*left(0), *right(0)]:
        fig.add_trace(trace)
    animated = [1, 2, 3, 4]
    equations = [
        r"$\bar p_b=\frac{1}{n_b}\sum_{i\in b}\hat p(x_i),\qquad \bar y_b=\frac{1}{n_b}\sum_{i\in b}y_i"
        r"\qquad(\text{calibrated: }\bar y_b\approx\bar p_b)$",
        rf"$\mathrm{{ECE}}=\sum_b\frac{{n_b}}{{n}}\lvert\bar p_b-\bar y_b\rvert,\qquad "
        rf"\text{{Brier}}=\frac1n\sum_i(\hat p_i-y_i)^2={fmt(brier, dec)}$",
    ]

    def state(t: int) -> str:
        r = rows[t]
        return (
            rf"$\text{{bin}}\ [{fmt(r['low'], 2)},\,{fmt(r['high'], 2)}]:\ n_b={r['count']},\ "
            rf"\bar p_b={fmt(r['mean_probability'], dec)},\ \bar y_b={fmt(r['fraction_positive'], dec)};\quad "
            rf"\mathrm{{ECE}}\ \text{{so far}}={fmt(running[t], dec)}$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=[*left(t), *right(t)], traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(len(rows))
    ]
    finish_layout(
        fig,
        title=title,
        subtitle=f"{len(rows)} non-empty {strategy} bins · ECE = {fmt(running[-1], dec)} · above the diagonal: "
                 "under-confident, below: over-confident",
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(rows))],
        slider_labels=[f"{r['low']:.2f}–{r['high']:.2f}" for r in rows],
        slider_prefix="Bin: ",
        frame_duration=frame_duration,
        feature_names=["mean predicted probability", "observed fraction of positives"],
        left_ranges=([0.0, 1.0], [0.0, 1.0]),
        right_axes={"x": dict(title="predicted probability", range=[0.0, 1.0]),
                    "y": dict(title="points", range=[0.0, peak * 1.08])},
        theme=theme,
    )
    record(fig, CALIBRATION_META_KEY, {
        "strategy": strategy, "edges": edges.tolist(), "mean_predicted": xs, "fraction_positive": ys,
        "counts": [r["count"] for r in rows], "ece": running[-1], "brier": brier,
    })
    return fig


__all__ = ["CALIBRATION_META_KEY", "build_calibration_figure", "calibration_bins"]
