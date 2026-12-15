r"""The decision threshold of a binary classifier.

A classifier outputs a score; the threshold turns it into a class.  Lowering
the threshold labels more points positive: the true-positive rate and the
false-positive rate both rise (one point moving along the ROC curve), recall
rises while precision usually falls (one point along the precision–recall
curve), and the confusion matrix shifts counts from its bottom row to its top
row.  The estimator's own threshold (probability 0.5, or decision value 0) is
marked on both curves.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import annotation_rows, color, fmt, record
from ..theme import get_base_layout, get_legend_props, get_sliders, get_updatemenus

THRESHOLD_META_KEY = "mlektic_threshold"
HIST_BINS = 30


def scores_of(estimator: Any, X: Any) -> tuple[np.ndarray, float, str]:
    """Positive-class scores, the estimator's own threshold, and the score's name."""
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X))[:, 1], 0.5, "P(y = 1 | x)"
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=float).ravel(), 0.0, "decision value f(x)"
    raise TypeError("visualize_threshold needs a classifier with predict_proba or decision_function.")


def rates(scores: np.ndarray, positive: np.ndarray, threshold: float) -> dict[str, float]:
    """Confusion counts and rates when ``score >= threshold`` predicts the positive class."""
    predicted = scores >= threshold
    tp = int(np.sum(predicted & positive))
    fp = int(np.sum(predicted & ~positive))
    fn = int(np.sum(~predicted & positive))
    tn = int(np.sum(~predicted & ~positive))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "tpr": recall, "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "accuracy": (tp + tn) / len(scores),
    }


def build_threshold_figure(
    estimator: Any,
    X: Any,
    y: np.ndarray,
    *,
    frames: int = 50,
    title: str,
    dec: int = 3,
    frame_duration: int = 150,
    theme: str | None = None,
) -> go.Figure:
    """Score histograms, ROC, precision–recall, and the confusion matrix at one moving threshold."""
    classes = np.asarray(estimator.classes_)
    if classes.size != 2:
        raise ValueError("visualize_threshold needs a binary classifier.")
    scores, default, score_name = scores_of(estimator, X)
    positive = np.asarray(y) == classes[1]
    if positive.all() or not positive.any():
        raise ValueError("y must contain both classes.")
    lo, hi = float(scores.min()), float(scores.max())
    pad = 1e-9 + 0.001 * (hi - lo)
    thresholds = np.linspace(hi + pad, lo - pad, frames)
    curve_thresholds = np.concatenate([[hi + pad], np.sort(np.unique(scores))[::-1], [lo - pad]])
    curve = [rates(scores, positive, t) for t in curve_thresholds]
    auc = float(np.trapezoid([c["tpr"] for c in curve], [c["fpr"] for c in curve]))
    states = [rates(scores, positive, t) for t in thresholds]
    at_default = rates(scores, positive, default)

    fig = go.Figure()
    edges = np.linspace(lo - pad, hi + pad, HIST_BINS + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    top = 0
    for label, mask, index in ((str(classes[0]), ~positive, 0), (str(classes[1]), positive, 1)):
        counts, _ = np.histogram(scores[mask], bins=edges)
        top = max(top, int(counts.max()))
        fig.add_trace(go.Bar(x=centres, y=counts, width=np.diff(edges), name=f"class {label}",
                             marker=dict(color=color(index), opacity=0.6), xaxis="x", yaxis="y",
                             hovertemplate=f"class {label}<br>score %{{x:.3f}}<br>%{{y}} rows<extra></extra>",
                             uid=f"THRESHOLD_HIST_{index}"))
    fig.update_layout(barmode="overlay")
    fig.add_trace(go.Scatter(x=[c["fpr"] for c in curve], y=[c["tpr"] for c in curve], mode="lines",
                             name=f"ROC (AUC = {auc:.3f})", line=dict(color="#636efa", width=2.5), xaxis="x2", yaxis="y2",
                             hovertemplate="FPR=%{x:.3f}<br>TPR=%{y:.3f}<extra></extra>", uid="THRESHOLD_ROC"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="rgba(160,160,160,0.6)", dash="dot"),
                             showlegend=False, xaxis="x2", yaxis="y2", hoverinfo="skip", uid="THRESHOLD_CHANCE"))
    fig.add_trace(go.Scatter(x=[c["recall"] for c in curve], y=[c["precision"] for c in curve], mode="lines",
                             name="Precision–recall", line=dict(color="#00cc96", width=2.5), xaxis="x3", yaxis="y3",
                             hovertemplate="recall=%{x:.3f}<br>precision=%{y:.3f}<extra></extra>", uid="THRESHOLD_PR"))
    fig.add_trace(go.Scatter(x=[at_default["fpr"]], y=[at_default["tpr"]], mode="markers", name=f"Estimator threshold ({default:g})",
                             marker=dict(symbol="star", size=15, color="#ffd166", line=dict(color="#111", width=1)),
                             hoverinfo="skip", xaxis="x2", yaxis="y2", uid="THRESHOLD_DEFAULT_ROC"))
    fig.add_trace(go.Scatter(x=[at_default["recall"]], y=[at_default["precision"]], mode="markers", showlegend=False,
                             marker=dict(symbol="star", size=15, color="#ffd166", line=dict(color="#111", width=1)),
                             hoverinfo="skip", xaxis="x3", yaxis="y3", uid="THRESHOLD_DEFAULT_PR"))

    cells = [(0, 1, "tp", "TP"), (1, 1, "fn", "FN"), (0, 0, "fp", "FP"), (1, 0, "tn", "TN")]
    total = len(scores)

    def moving(t: int) -> list[go.Scatter]:
        s = states[t]
        threshold = float(np.clip(thresholds[t], lo, hi))
        return [
            go.Scatter(x=[threshold, threshold], y=[0, 1.08 * top], mode="lines", name="Threshold τ",
                       line=dict(color="#ef553b", width=2.5), xaxis="x", yaxis="y", hoverinfo="skip",
                       uid="THRESHOLD_LINE"),
            go.Scatter(x=[s["fpr"]], y=[s["tpr"]], mode="markers", showlegend=False,
                       marker=dict(size=13, color="#ef553b", line=dict(color="#ffffff", width=2)),
                       xaxis="x2", yaxis="y2", hoverinfo="skip", uid="THRESHOLD_ROC_POINT"),
            go.Scatter(x=[s["recall"]], y=[s["precision"]], mode="markers", showlegend=False,
                       marker=dict(size=13, color="#ef553b", line=dict(color="#ffffff", width=2)),
                       xaxis="x3", yaxis="y3", hoverinfo="skip", uid="THRESHOLD_PR_POINT"),
            go.Scatter(
                x=[c[0] for c in cells], y=[c[1] for c in cells], mode="markers+text",
                text=[f"{name}<br>{s[key]}" for _, _, key, name in cells], textfont=dict(size=12, color="#ffffff"),
                marker=dict(symbol="square", size=46,
                            color=[color(1) if key in ("tp", "tn") else color(0) for _, _, key, _ in cells],
                            opacity=[0.25 + 0.75 * s[key] / total for _, _, key, _ in cells]),
                showlegend=False, xaxis="x4", yaxis="y4", hoverinfo="skip", uid="THRESHOLD_CONFUSION",
            ),
        ]

    first = len(fig.data)
    for trace in moving(0):
        fig.add_trace(trace)
    animated = list(range(first, len(fig.data)))

    equations = [
        rf"$\hat y=1\iff s(x)\ge\tau,\quad s(x)=\text{{{score_name}}}$",
        r"$\text{TPR}=\text{recall}=\frac{TP}{TP+FN},\quad \text{FPR}=\frac{FP}{FP+TN},\quad "
        r"\text{precision}=\frac{TP}{TP+FP}$",
    ]

    def state(t: int) -> str:
        s = states[t]
        return (
            rf"$\tau={fmt(float(thresholds[t]), dec)}:\quad \text{{TPR}}={fmt(s['tpr'], dec)},\ "
            rf"\text{{FPR}}={fmt(s['fpr'], dec)},\ \text{{precision}}={fmt(s['precision'], dec)},\ "
            rf"F_1={fmt(s['f1'], dec)},\ \text{{accuracy}}={fmt(s['accuracy'], dec)}$"
        )

    fig.frames = [
        go.Frame(name=str(t), data=moving(t), traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(frames)
    ]
    sliders = get_sliders(frames, theme=theme)
    for step, t in zip(sliders[0]["steps"], range(frames)):
        step["label"] = f"{thresholds[t]:.2f}"
    sliders[0]["currentvalue"]["prefix"] = "Threshold τ = "
    fig.update_layout(
        **get_base_layout(
            f"{title}<br><span style='font-size:12px'>Lowering τ labels more rows positive · "
            f"{int(positive.sum())} positive and {int((~positive).sum())} negative rows · "
            f"the star is the estimator's threshold</span>",
            margin_t=190, theme=theme,
        ),
        annotations=annotation_rows([*equations, state(0)], theme=theme),
        sliders=sliders,
        updatemenus=get_updatemenus(frame_duration, theme=theme),
        legend={**get_legend_props(theme=theme), "x": 0.465, "y": 0.86, "xanchor": "left", "yanchor": "top",
                "font": {"size": 11}},
        xaxis=dict(domain=[0.0, 0.44], title=score_name, anchor="y"),
        yaxis=dict(domain=[0.58, 0.86], title="rows", range=[0, 1.1 * top], anchor="x"),
        xaxis2=dict(domain=[0.7, 1.0], title="false-positive rate", range=[-0.02, 1.02], anchor="y2"),
        yaxis2=dict(domain=[0.58, 0.86], title="true-positive rate", range=[-0.02, 1.02], anchor="x2"),
        xaxis3=dict(domain=[0.0, 0.44], title="recall", range=[-0.02, 1.02], anchor="y3"),
        yaxis3=dict(domain=[0.0, 0.30], title="precision", range=[-0.02, 1.05], anchor="x3"),
        xaxis4=dict(domain=[0.7, 1.0], range=[-0.6, 1.6], tickvals=[0, 1],
                    ticktext=[f"predicted {classes[1]}", f"predicted {classes[0]}"], anchor="y4", showgrid=False,
                    zeroline=False),
        yaxis4=dict(domain=[0.0, 0.30], range=[-0.6, 1.6], tickvals=[1, 0],
                    ticktext=[f"actual {classes[1]}", f"actual {classes[0]}"], anchor="x4", showgrid=False,
                    zeroline=False),
    )
    record(
        fig,
        THRESHOLD_META_KEY,
        {
            "score": score_name,
            "estimator_threshold": default,
            "thresholds": thresholds.tolist(),
            "auc": auc,
            "at_estimator_threshold": at_default,
            "states": states,
            "positive_class": classes[1].item() if hasattr(classes[1], "item") else classes[1],
        },
    )
    return fig


__all__ = ["THRESHOLD_META_KEY", "build_threshold_figure", "rates", "scores_of"]
