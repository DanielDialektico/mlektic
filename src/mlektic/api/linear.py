"""Public API for linear-regression visualization."""

from __future__ import annotations

from numbers import Real

import numpy as np

from ..mathematics import attach_math_contract, build_linear_math_contract
from ..services.linear_history import fit_history
from ..visualization.design import apply_visual_system, default_theme, resolve_visual_spec
from ..visualization.feature_terms import fold_constant_features, transformed_feature_space
from ..visualization.linear.prediction import explain_lr_prediction
from ..visualization.linear.router import build_lr_figure
from ..visualization.theme import (
    annotate_history_semantics,
    annotate_loss_semantics,
    apply_feature_axis_names,
    attach_highlight,
    configure_animation,
)
from ..visualization.titles import linear_title


def visualize_lr(
    trained_estimator,
    X,
    y,
    *,
    steps=60,
    mode="auto",
    show_loss=True,
    show_diagnostics="auto",
    title=None,
    show_history_context=True,
    smooth="ema",
    smooth_beta=0.85,
    strict_loss=False,
    baseline="mean",
    display_space="original",
    metrics=None,
    dec=4,
    frame_duration=80,
    transition_duration=None,
    animation_mode="auto",
    fps=None,
    interpolation_frames=3,
    max_frames=60,
    frame_step=10,
    detail="essential",
    show_objective="auto",
    show_regularization="auto",
    feature_names=None,
    sample_index=None,
    theme=None,
    format="dashboard",
    density=None,
    size="default",
    width=None,
    height=None,
    responsive=False,
    fit_width=True,
    reduced_motion=False,
):
    """
    Generate an animated visualization for a linear regression model.

    This is the primary public API for tabular linear models. Because the
    estimator is already fitted, Mlektic does not claim to recover its original
    ``fit`` history. Incremental estimators are replayed over a clone and close
    with an explicitly labeled exact fitted endpoint; non-incremental
    estimators use a labeled synthetic interpolation. The figure subtitle,
    slider, and ``layout.meta`` expose every resolved state origin.

    Args:
        trained_estimator: A fitted scikit-learn estimator or Pipeline.
        X (np.ndarray): The feature matrix used for training.
        y (np.ndarray): The target vector.
        steps (int, optional): Semantic checkpoints constructed before display
            decimation. This is not necessarily the number of rendered frames.
        mode (str, optional): ``"auto"`` resolves replay for incremental
            estimators and interpolation otherwise. ``"iterative"`` requests
            reconstructed intermediate states plus an exact fitted endpoint,
            while ``"final_interp"`` requests synthetic interpolation.
        show_loss (bool, optional): Whether to display the loss curve alongside the main plot. Defaults to True.
        show_diagnostics (bool, optional): With three or more inputs, add a band
            of three animated panels below the equation: the coefficients as
            bars, predicted against observed values, and residuals against
            predictions (up to 400 evenly spaced points). ``"auto"`` (the
            default) adds it exactly when there are three or more inputs;
            ``False`` keeps the figure without it.
        title (str, optional): The title of the plot. Defaults to None.
        show_history_context (bool, optional): Whether to add the provenance and
            N/K subtitle below the title. Defaults to True. Slider labels and
            ``layout.meta`` retain the same history context when False.
        smooth (str, optional): Display smoothing for replay loss (``"ema"``
            or ``None``). Synthetic interpolation already defines a smooth
            mathematical path and displays raw empirical evaluation so its
            endpoint stays exact. Raw values remain available as ``loss_raw``.
        smooth_beta (float, optional): Beta parameter for EMA smoothing. Defaults to 0.85.
        strict_loss (bool, optional): If True, throw errors if loss cannot be animated cleanly. Defaults to False.
        baseline (str, optional): Initial reference line for the loss curve ("mean" or "zeros"). Defaults to "mean".
        display_space (str, optional): Parameter display space ("original" or "scaled"). Defaults to "original".
        metrics (Sequence[str] | dict, optional): Built-in metric names or custom metric callables.
        dec (int, optional): The number of decimal places to format the parameters. Defaults to 4.
        frame_duration (int, optional): Native-frame duration in milliseconds.
            In hybrid mode it is divided by ``interpolation_frames`` when
            ``fps`` is omitted. Defaults to 80.
        transition_duration (int | None, optional): Interpolation duration for 2D
            traces. ``None`` derives a smooth value from ``frame_duration``; ``0``
            disables transitions.
        animation_mode (str, optional): ``"auto"`` enables hybrid trace-only
            animation with a trace-based evolving LaTeX equation for
            one-dimensional regression. ``"native"`` preserves semantic
            frames and dynamic LaTeX layout substitutions, and ``"hybrid"``
            explicitly requests synchronized trace subframes.
        fps (int | None, optional): Visual frames per second in hybrid mode. If
            omitted, ``frame_duration`` is divided across the visual subframes.
            Values from 30 to 45 are recommended for Jupyter and Colab.
        interpolation_frames (int, optional): Visual intervals inserted between
            consecutive training checkpoints in hybrid mode. Defaults to 3.
        max_frames (int | None, optional): Maximum semantic checkpoints retained
            for display. Source coordinates remain in history metadata.
        frame_step (int | None, optional): Source-position stride used only when
            ``max_frames`` is ``None``.
        detail (str, optional): Mathematical density: ``"essential"`` keeps
            the compact main figure, ``"academic"`` adds a fitted-model
            derivation, and ``"complete"`` also exposes preprocessing,
            regularization, and optimizer caveats. The animated mathematical
            equation belongs to the main figure at every detail level; the
            fitted-model panel is separate.
        show_objective ("auto" | bool, optional): Show the exact empirical MSE
            convention in the mathematical panel. ``"auto"`` enables it for
            academic and complete detail.
        show_regularization ("auto" | bool, optional): Show the estimator-backed
            penalty family and public strength parameter. Exact private
            normalization is never inferred. ``"auto"`` enables this in the
            complete detail level.
        feature_names (Sequence[str] | None, optional): Names for the original
            input features. They label the visible model-input axes; equations
            retain canonical symbols such as ``x_1`` and ``x_1^2``. DataFrame
            columns are used automatically.
        sample_index (int | None, optional): Training observation used for the
            visible contribution calculation. ``None`` selects index 0.
        theme (str | None, optional): Layout theme (``"classic"``, ``"academic"``,
            ``"classroom"``, ``"compact"``, ``"accessible"``) or skin. ``None``
            uses the ``"dusk"`` skin; pass ``"classic"`` for the unskinned dashboard.
        format (str, optional): Composition preset: ``"dashboard"`` keeps the
            existing figure, ``"compact"`` reduces unused space, and
            ``"report"`` produces a static final-state composition.
        density (str | None, optional): Alias for mathematical ``detail``.
            When omitted, ``detail`` remains authoritative.
        size (str, optional): Named canvas preset: ``"default"``, ``"compact"``,
            ``"notebook"``, ``"wide"``, or ``"classroom"``.
        width (int | None, optional): Explicit canvas width. It overrides the
            named size when supplied.
        height (int | None, optional): Explicit canvas height. It overrides the
            named size when supplied.
        responsive (bool, optional): Make the resolved composition scale with
            its container. Structural reflow is selected with ``format``.
        fit_width (bool, optional): Scale the figure down, never up, when its
            container is narrower than it, so nothing scrolls out of view.
            ``False`` keeps the exact pixel width. Ignored with ``responsive=True``.
        reduced_motion (bool, optional): Render the exact final state without
            animation controls. Defaults to False, preserving fluid motion.

    Returns:
        plotly.graph_objects.Figure: The animated Plotly figure object.
    """
    theme = default_theme(theme)
    visual_spec = resolve_visual_spec(
        detail=detail,
        theme=theme,
        format=format,
        density=density,
        size=size,
        width=width,
        height=height,
        responsive=responsive,
        fit_width=fit_width,
        reduced_motion=reduced_motion,
    )
    detail = visual_spec.density
    X_array = np.asarray(X)
    dimensions = 1 if X_array.ndim == 1 else int(X_array.shape[1])
    if show_diagnostics == "auto":
        show_diagnostics = dimensions >= 3
    flags = (show_loss, strict_loss, show_history_context, show_diagnostics)
    if not all(isinstance(value, bool) for value in flags):
        raise TypeError(
            "show_loss, strict_loss, and show_history_context must be boolean values, "
            "and show_diagnostics a boolean value or 'auto'."
        )
    if show_diagnostics and dimensions <= 2:
        raise ValueError("show_diagnostics applies to linear models with three or more inputs.")
    if not isinstance(dec, int) or isinstance(dec, bool) or dec < 0:
        raise ValueError("dec must be a non-negative integer.")
    if not isinstance(frame_duration, Real) or isinstance(frame_duration, bool) or frame_duration < 0:
        raise ValueError("frame_duration must be a non-negative real number.")
    if transition_duration is not None and (
        not isinstance(transition_duration, Real)
        or isinstance(transition_duration, bool)
        or transition_duration < 0
    ):
        raise ValueError("transition_duration must be a non-negative real number or None.")
    if animation_mode not in {"auto", "native", "hybrid"}:
        raise ValueError("animation_mode must be 'auto', 'native', or 'hybrid'.")
    if not isinstance(interpolation_frames, int) or interpolation_frames < 1:
        raise ValueError("interpolation_frames must be a positive integer.")
    if fps is not None and (not isinstance(fps, Real) or isinstance(fps, bool) or fps <= 0):
        raise ValueError("fps must be a positive number or None.")

    resolved_animation_mode = animation_mode
    if animation_mode == "auto":
        resolved_animation_mode = "hybrid" if dimensions == 1 else "native"
    if resolved_animation_mode == "hybrid" and dimensions != 1:
        raise ValueError("Hybrid animation is currently available for one-dimensional regression only.")

    visual_frame_duration = frame_duration
    if resolved_animation_mode == "hybrid":
        visual_frame_duration = (
            max(1, round(1000 / fps))
            if fps is not None
            else max(1, round(frame_duration / interpolation_frames))
        )

    hist = fit_history(
        trained_estimator,
        X,
        y,
        steps=steps,
        mode=mode,
        smooth=smooth,
        smooth_beta=smooth_beta,
        baseline=baseline,
        display_space=display_space,
        metrics=metrics,
        max_frames=max_frames,
        frame_step=frame_step,
    )

    math_contract = build_linear_math_contract(
        trained_estimator,
        X,
        y,
        history=hist,
        detail=detail,
        show_objective=show_objective,
        show_regularization=show_regularization,
        feature_names=feature_names,
        sample_index=sample_index,
        dec=dec,
    )

    transformed = transformed_feature_space(trained_estimator, X, math_contract) if dimensions > 1 else {}
    equation_names = (
        math_contract["symbolic_feature_names"]
        if dimensions == 1 and math_contract["dimensions"]["features"] > 1
        else transformed.get("feature_names")
    )
    # Equations show one intercept: a constant "1" feature joins θ0 for display.
    display_hist, equation_names, transformed_X = fold_constant_features(
        hist,
        equation_names,
        transformed_X=transformed.get("transformed_X"),
        keys=("equation_w_hist", "equation_b_hist"),
    )
    fig = build_lr_figure(
        X,
        y,
        history=display_hist,
        show_loss=show_loss,
        title=title if title is not None else linear_title(trained_estimator, X),
        strict_loss=strict_loss,
        dec=dec,
        frame_duration=visual_frame_duration,
        animation_mode=resolved_animation_mode,
        interpolation_frames=interpolation_frames,
        equation_location="math_band",
        equation_feature_names=equation_names,
        transformed_X=transformed_X,
        theme=theme,
        show_diagnostics=show_diagnostics,
    )

    configure_animation(fig, visual_frame_duration, transition_duration)
    annotate_history_semantics(fig, hist, show_title=show_history_context)
    annotate_loss_semantics(fig, hist)
    attach_math_contract(fig, math_contract, theme=theme)
    apply_visual_system(fig, visual_spec, family="linear")
    apply_feature_axis_names(fig, math_contract["feature_space"]["input_feature_names"])
    return attach_highlight(fig, theme=theme)


__all__ = ["visualize_lr", "fit_history", "build_lr_figure", "explain_lr_prediction"]
