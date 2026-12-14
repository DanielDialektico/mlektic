"""Progress-axis ticks that match the labels the slider shows.

The loss panel's horizontal axis and the slider both count the same states.
Plotly's slider labels every ``k``-th step, with ``k`` the smallest stride that
keeps its widest label clear of the next one. The loss axis used to pick its
own, evenly spread ticks, so the two scales disagreed (1, 14, 24, 38 on the
axis; 1, 7, 14, 21 on the slider). The axis now ticks steps the slider labels
(multiples of its stride, thinned) and the final state, where both scales end,
at most :data:`MAXIMUM_TICKS` ticks.

Plotly computes the stride in the browser from measured label widths, which
Python can only estimate (a skin may also change the slider's typeface). The
estimate places the ticks in the figure itself; :func:`timeline_script`
re-reads the stride Plotly actually used and corrects the ticks when it
differs, in every display path that runs the figure's scripts.
"""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

from .legend_layout import _figure_size

TIMELINE_META_KEY = "mlektic_timeline"
MAXIMUM_TICKS = 9
# Plotly's slider constants (src/components/sliders/constants.js).
_STEP_INSET_PX = 10.0
_LABEL_PADDING_PX = 8.0
# Advance widths of Helvetica/Arial, in em; other characters use _DEFAULT_EM.
_EM = {**dict.fromkeys("0123456789", 0.556), "%": 0.889, ".": 0.278, ",": 0.278, " ": 0.278,
       "-": 0.333, "i": 0.222, "l": 0.222, "j": 0.222, "f": 0.278, "t": 0.278, "r": 0.333,
       "m": 0.833, "w": 0.722}
_DEFAULT_EM = 0.556


def _text_width(text: str, size: float) -> float:
    return sum(_EM.get(char, 0.667 if char.isupper() else _DEFAULT_EM) for char in str(text)) * size


def slider_label_stride(fig: Any, slider: Any) -> int:
    """Estimate the stride Plotly uses between the labels of ``slider``."""
    steps = list(slider.steps or ())
    if len(steps) < 2:
        return 1
    width, _, margin = _figure_size(fig)
    plot_w = max(1.0, width - margin["l"] - margin["r"])
    length = float(slider.len if slider.len is not None else 1.0)
    length_px = length * plot_w if (slider.lenmode or "fraction") == "fraction" else length
    pad = slider.pad
    pad_px = (float(pad.l or 0) + float(pad.r or 0)) if pad is not None else 0.0
    available = (length_px - pad_px - 2.0 * _STEP_INSET_PX) / (len(steps) - 1)
    font = slider.font.size if slider.font is not None and slider.font.size else None
    size = float(font or (fig.layout.font.size if fig.layout.font is not None else None) or 12.0)
    widest = max(_text_width(step.label if step.label is not None else "", size) for step in steps)
    return max(1, math.ceil((widest + _LABEL_PADDING_PX) / max(available, 1e-9)))


def timeline_positions(count: int, stride: int, maximum: int = MAXIMUM_TICKS) -> list[int]:
    """Steps the slider labels (multiples of ``stride``) and the final state, at most ``maximum``.

    The final state (the fitted endpoint) is always ticked, where both scales
    end; it replaces the last labelled step when the two would crowd each other.
    """
    if count <= 0:
        return []
    stride = max(1, stride)
    shown = list(range(0, count, stride))
    every = max(1, math.ceil(len(shown) / max(1, maximum - 1)))
    picks = shown[::every]
    end = count - 1
    if picks[-1] != end:
        if len(picks) > 1 and end - picks[-1] < stride * every / 2:
            picks[-1] = end
        else:
            picks.append(end)
    return picks


def mark_timeline_axes(fig: Any, axes: Sequence[str], *, slider: int = 0) -> None:
    """Record that ``axes`` count the slider's states, one unit per step."""
    if not axes:
        return
    meta = dict(fig.layout.meta or {}) if isinstance(fig.layout.meta, dict) else {}
    meta[TIMELINE_META_KEY] = {"axes": list(axes), "slider": slider, "maximum": MAXIMUM_TICKS}
    fig.update_layout(meta=meta)


def _timeline(fig: Any) -> dict | None:
    meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
    timeline = meta.get(TIMELINE_META_KEY)
    sliders = list(fig.layout.sliders or ())
    if not isinstance(timeline, dict) or not timeline.get("axes"):
        return None
    if int(timeline.get("slider", 0)) >= len(sliders):
        return None
    return timeline


def align_timeline_ticks(fig: Any) -> dict[str, Any]:
    """Tick the marked progress axes at the steps the slider labels."""
    timeline = _timeline(fig)
    if timeline is None:
        return {}
    slider = fig.layout.sliders[int(timeline.get("slider", 0))]
    labels = [str(step.label if step.label is not None else "") for step in slider.steps or ()]
    stride = slider_label_stride(fig, slider)
    positions = timeline_positions(len(labels), stride, int(timeline.get("maximum", MAXIMUM_TICKS)))
    for name in timeline["axes"]:
        axis = getattr(fig.layout, name, None)
        if axis is None:
            continue
        axis.update(tickmode="array", tickvals=positions, ticktext=[labels[index] for index in positions])
    return {"estimated_stride": stride, "tick_positions": positions}


def timeline_script(fig: Any) -> str | None:
    """JavaScript that re-ticks the progress axes with the stride Plotly actually used."""
    if _timeline(fig) is None:
        return None
    key = json.dumps(TIMELINE_META_KEY)
    return (
        "var gd=document.getElementById(id);"
        "if(gd&&window.Plotly&&gd.layout&&gd.layout.meta){"
        f"var t=gd.layout.meta[{key}],full=gd._fullLayout,i=(t&&t.slider)||0;"
        "var s=full&&full.sliders&&full.sliders[i],steps=gd.layout.sliders&&gd.layout.sliders[i]&&gd.layout.sliders[i].steps;"
        "if(t&&s&&s._dims&&steps){"
        "var k=Math.max(1,s._dims.labelStride||1),shown=[];"
        "for(var j=0;j<steps.length;j+=k)shown.push(j);"
        "var e=Math.max(1,Math.ceil(shown.length/Math.max(1,(t.maximum||9)-1))),p=shown.filter(function(_,n){return n%e===0;});"
        "var end=steps.length-1;if(p[p.length-1]!==end){if(p.length>1&&end-p[p.length-1]<k*e/2)p[p.length-1]=end;else p.push(end);}"
        "var u={},same=true;"
        "t.axes.forEach(function(a){var ax=gd.layout[a]||{},v=ax.tickvals||[];"
        "if(v.length!==p.length||p.some(function(x,n){return v[n]!==x;}))same=false;"
        "u[a+'.tickvals']=p;u[a+'.ticktext']=p.map(function(x){return String(steps[x].label);});});"
        "if(!same)Plotly.relayout(gd,u);}}"
    )


__all__ = [
    "MAXIMUM_TICKS",
    "TIMELINE_META_KEY",
    "align_timeline_ticks",
    "mark_timeline_axes",
    "slider_label_stride",
    "timeline_positions",
    "timeline_script",
]
