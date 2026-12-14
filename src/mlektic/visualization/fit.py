"""Scale a figure down to its container, keeping its pixel layout.

Figures are composed in pixels (1100 px wide by default): equations, metric
cards, and controls sit at exact positions that a reflow would break.  In a
narrower notebook pane the right side, with the metric cards and the slider's
end, used to scroll out of view.

:func:`fit_width_script` returns JavaScript that measures the space the figure
has and, when it is narrower than the figure, scales the whole figure down
with a CSS transform (never up).  Plotly maps the pointer through CSS
transforms, so hover, sliders, and buttons keep working.  The plot element's
own box takes the scaled size, so the page around it closes up; its content,
drawn at full size, overflows that box and the transform brings it back
inside.  The script
re-measures when the container is resized.  Responsive figures, which Plotly
itself resizes, and figures built with ``fit_width=False`` keep their width.
"""

from __future__ import annotations

from typing import Any

# Below this the composition would be unreadable; it scrolls instead.
MINIMUM_SCALE = 0.45


def fits_width(fig: Any) -> bool:
    """Whether the figure asks to be scaled down to a narrower container."""
    meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
    visual = meta.get("mlektic_visual") or {}
    return bool(visual.get("fit_width")) and not visual.get("responsive")


def fit_width_script(fig: Any) -> str:
    """JavaScript (run with ``id`` bound to the plot div's id) that fits the figure, or ``""``."""
    if not fits_width(fig):
        return ""
    return (
        "(function(){var gd=document.getElementById(id);"
        "if(!gd||gd.__mlekticFit)return;gd.__mlekticFit=true;"
        # The nearest ancestor that clips or scrolls its content bounds the figure.
        "function host(){var e=gd.parentElement;while(e&&e!==document.body&&e!==document.documentElement){"
        "var o=getComputedStyle(e).overflowX;if(o!=='visible')return e;e=e.parentElement;}"
        "return document.documentElement;}"
        "function px(v){return parseFloat(v)||0;}"
        "function fit(){var full=gd._fullLayout;if(!full||!full.width)return;"
        "var W=full.width,H=full.height,h=host(),cs=getComputedStyle(h),r=h.getBoundingClientRect();"
        "var inner=h===document.documentElement?h.clientWidth:h.clientWidth-px(cs.paddingLeft)-px(cs.paddingRight);"
        "var left=h===document.documentElement?gd.getBoundingClientRect().left+window.scrollX"
        ":gd.getBoundingClientRect().left-r.left-h.clientLeft-px(cs.paddingLeft)+h.scrollLeft;"
        "var avail=inner-Math.max(0,left)-2,s=Math.min(1,avail/W);"
        f"if(!(s>={MINIMUM_SCALE})||s>0.995)s=1;"
        "if(gd.__mlekticScale===s)return;gd.__mlekticScale=s;"
        "if(gd.__mlekticBox===undefined)gd.__mlekticBox=[gd.style.width,gd.style.height];"
        "if(s===1){gd.style.transform='';gd.style.width=gd.__mlekticBox[0];gd.style.height=gd.__mlekticBox[1];}"
        "else{gd.style.transformOrigin='0 0';gd.style.transform='scale('+s+')';"
        "gd.style.width=(W*s)+'px';gd.style.height=(H*s)+'px';}"
        "gd.setAttribute('data-mlektic-scale',String(s));}"
        "fit();"
        "if(window.ResizeObserver){new ResizeObserver(function(){fit();}).observe(host());}"
        "window.addEventListener('resize',fit);"
        "})();"
    )


__all__ = ["MINIMUM_SCALE", "fit_width_script", "fits_width"]
