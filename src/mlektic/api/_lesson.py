"""Shared finishing steps for the lesson figures.

Every lesson builder returns a plain Plotly figure; these steps give it the
same animation timing, visual system (theme, size, fit to the container,
Step button, skins), and notebook playback as the classic figures.
"""

from __future__ import annotations

from numbers import Real
from typing import Any

from ..visualization.design import apply_visual_system, default_theme, resolve_visual_spec
from ..visualization.theme import attach_highlight, configure_animation


def check_count(name: str, value: Any, *, minimum: int = 1, allow_none: bool = False) -> None:
    """Reject anything but an integer of at least ``minimum`` (or ``None`` when allowed)."""
    if value is None and allow_none:
        return
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        suffix = " or None" if allow_none else ""
        raise ValueError(f"{name} must be an integer of at least {minimum}{suffix}.")


def check_fitted(estimator: Any) -> None:
    """Raise scikit-learn's ``NotFittedError`` when an estimator (or pipeline) is unfitted."""
    from sklearn.utils.validation import check_is_fitted

    from ..visualization._lesson_pipeline import final_estimator

    check_is_fitted(estimator)
    final = final_estimator(estimator)
    if final is not estimator:
        check_is_fitted(final)


def check_duration(name: str, value: Any, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if not isinstance(value, Real) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative number" + (" or None." if allow_none else "."))


def finish_lesson(
    fig: Any,
    *,
    family: str,
    theme: str | None,
    format: str,
    density: str | None,
    size: str,
    width: int | None,
    height: int | None,
    responsive: bool,
    fit_width: bool,
    reduced_motion: bool,
    frame_duration: int,
    transition_duration: int | None = None,
    detail: str = "essential",
) -> Any:
    """Apply timing, the visual system, and notebook playback to a lesson figure."""
    check_duration("frame_duration", frame_duration)
    check_duration("transition_duration", transition_duration, allow_none=True)
    spec = resolve_visual_spec(
        detail=detail,
        theme=default_theme(theme),
        format=format,
        density=density,
        size=size,
        width=width,
        height=height,
        responsive=responsive,
        reduced_motion=reduced_motion,
        fit_width=fit_width,
    )
    if fig.frames:
        configure_animation(fig, int(frame_duration), transition_duration)
    apply_visual_system(fig, spec, family=family)
    return attach_highlight(fig)


__all__ = ["check_count", "check_duration", "check_fitted", "finish_lesson"]
