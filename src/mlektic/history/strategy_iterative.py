"""Iterative strategy for history capture."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_squared_error

from ..adapters.base import BaseModelAdapter
from ..utils.math import _binary_log_loss_from_p, _multiclass_cross_entropy
from .base import HistoryCaptureStrategy


class IterativeCapture(HistoryCaptureStrategy):
    """Captures history by iteratively fitting the model step by step."""

    def capture_linear(self, adapter: BaseModelAdapter, X: np.ndarray, y: np.ndarray, config) -> dict:
        """Capture linear-regression history through incremental replay."""
        _, d = X.shape
        steps = config.steps

        # We need a new adapter instance configured for replay
        replay_adapter, zero_initialized = _start_replay(adapter, X, y)
        positions, schedule_detail = _replay_schedule(adapter, len(X), steps, zero_initialized)
        source_detail = _replay_source_detail(adapter, replay_adapter)
        source_detail.update(
            endpoint_policy="supplied_fitted_estimator",
            replayed_states=max(0, steps - 1),
            total_states=steps,
            **schedule_detail,
        )
        state_origins = np.full(steps, "replayed", dtype="<U16")
        state_origins[-1] = "fitted_estimator"

        grid = {}
        y_line_hist = z_plane_hist = None
        Xg_pred = None

        if d == 1:
            x1_grid = np.linspace(float(X[:, 0].min()), float(X[:, 0].max()), config.grid_1d_points)
            grid["x1_grid"] = x1_grid
            y_line_hist = np.zeros((steps, x1_grid.size), dtype=float)
            Xg_pred = x1_grid.reshape(-1, 1)
        elif d == 2:
            x1_grid = np.linspace(float(X[:, 0].min()), float(X[:, 0].max()), config.grid_2d_points)
            x2_grid = np.linspace(float(X[:, 1].min()), float(X[:, 1].max()), config.grid_2d_points)
            X1g, X2g = np.meshgrid(x1_grid, x2_grid)
            grid["x1_grid"] = x1_grid
            grid["x2_grid"] = x2_grid
            grid["X1g"] = X1g
            grid["X2g"] = X2g
            z_plane_hist = np.zeros((steps, X1g.shape[0], X1g.shape[1]), dtype=float)
            Xg_pred = np.column_stack([X1g.ravel(), X2g.ravel()])

        loss_hist = np.zeros(steps, dtype=float)
        w_hist = np.zeros((steps, d), dtype=float)
        b_hist = np.zeros(steps, dtype=float)

        equation_w0, equation_b0 = replay_adapter.extract_linear_theta()
        equation_w_hist = equation_b_hist = None
        if equation_w0 is not None and equation_b0 is not None:
            equation_w0 = np.asarray(equation_w0, dtype=float).ravel()
            equation_w_hist = np.zeros((steps, equation_w0.size), dtype=float)
            equation_b_hist = np.zeros(steps, dtype=float)

        def _record_step(t, adapter_inst):
            y_pred = adapter_inst.predict(X)
            loss_hist[t] = float(mean_squared_error(y, y_pred))

            gt = adapter_inst.predict(Xg_pred) if Xg_pred is not None else None
            if gt is not None:
                if d == 1:
                    y_line_hist[t] = gt
                elif d == 2:
                    z_plane_hist[t] = gt.reshape(X1g.shape)

            wt, bt = adapter_inst.extract_linear_theta(d_expected=d)
            if wt is not None:
                w_hist[t] = wt
                b_hist[t] = bt
            equation_wt, equation_bt = adapter_inst.extract_linear_theta()
            if equation_w_hist is not None and equation_wt is not None:
                equation_w_hist[t] = np.asarray(equation_wt, dtype=float).ravel()
                equation_b_hist[t] = float(equation_bt)

        # State 0 is the documented initial parameter vector when it is known,
        # otherwise the first replayed epoch.
        _record_step(0, replay_adapter)
        _run_replay(replay_adapter, X, y, positions, zero_initialized, _record_step)

        # The replay is an explanatory reconstruction, not the estimator's
        # original fit trajectory. Reserve the last state for the exact model
        # supplied by the user so every visualization ends at model truth.
        y_pred_final = adapter.predict(X)
        loss_hist[-1] = float(mean_squared_error(y, y_pred_final))
        final_grid = adapter.predict(Xg_pred) if Xg_pred is not None else None
        if final_grid is not None:
            if d == 1:
                y_line_hist[-1] = final_grid
            elif d == 2:
                z_plane_hist[-1] = final_grid.reshape(X1g.shape)
        w_final, b_final = adapter.extract_linear_theta(d_expected=d)
        if w_final is not None:
            w_hist[-1] = w_final
            b_hist[-1] = b_final
        equation_w_final, equation_b_final = adapter.extract_linear_theta()
        if equation_w_hist is not None and equation_w_final is not None:
            equation_w_hist[-1] = np.asarray(equation_w_final, dtype=float).ravel()
            equation_b_hist[-1] = float(equation_b_final)

        scaler_params = replay_adapter.get_scaler_params()
        coefficient_space = config.display_space
        if replay_adapter.is_pipeline and len(replay_adapter.estimator.steps) > 1 and not any(
            value is not None for value in scaler_params
        ):
            coefficient_space = "transformed"
        return {
            "history_kind": "iterative",
            "history_source": "replayed",
            "source_detail": source_detail,
            "state_origins": state_origins,
            "step_indices": np.arange(1, steps + 1, dtype=int),
            "loss_hist": loss_hist,
            "grid": grid,
            "y_line_hist": y_line_hist,
            "z_plane_hist": z_plane_hist,
            "w_hist_learned": w_hist if np.any(w_hist) else None,
            "b_hist_learned": b_hist if np.any(b_hist) else None,
            "equation_w_hist": equation_w_hist,
            "equation_b_hist": equation_b_hist,
            "scaler_params": scaler_params,
            "coefficient_space": coefficient_space,
        }

    def capture_logistic(self, adapter: BaseModelAdapter, X: np.ndarray, y: np.ndarray, config) -> dict:
        """Capture logistic-regression history through incremental replay."""
        _, d = X.shape
        steps = config.steps

        replay_adapter, zero_initialized = _start_replay(adapter, X, y)
        positions, schedule_detail = _replay_schedule(adapter, len(X), steps, zero_initialized)
        source_detail = _replay_source_detail(adapter, replay_adapter)
        source_detail.update(
            endpoint_policy="supplied_fitted_estimator",
            replayed_states=max(0, steps - 1),
            total_states=steps,
            **schedule_detail,
        )
        state_origins = np.full(steps, "replayed", dtype="<U16")
        state_origins[-1] = "fitted_estimator"
        classes = replay_adapter.classes if replay_adapter.classes is not None else np.unique(y)
        K = len(classes)
        is_multiclass = K > 2
        probability_link = (
            replay_adapter.resolve_multiclass_link(X, config.multiclass_link)
            if is_multiclass
            else "sigmoid"
        )

        grid = {}
        p_line_hist = p_plane_hist = p_curves_hist = p_surfaces_hist = None
        Xg_pred = None

        if d == 1:
            x1_grid = np.linspace(float(X[:, 0].min()), float(X[:, 0].max()), config.grid_1d_points)
            grid["x1_grid"] = x1_grid
            Xg_pred = x1_grid.reshape(-1, 1)
            if not is_multiclass:
                p_line_hist = np.zeros((steps, x1_grid.size), dtype=float)
            else:
                p_curves_hist = np.zeros((steps, x1_grid.size, K), dtype=float)

        elif d == 2:
            x1_grid = np.linspace(float(X[:, 0].min()), float(X[:, 0].max()), config.grid_2d_points)
            x2_grid = np.linspace(float(X[:, 1].min()), float(X[:, 1].max()), config.grid_2d_points)
            X1g, X2g = np.meshgrid(x1_grid, x2_grid)
            grid.update({"x1_grid": x1_grid, "x2_grid": x2_grid, "X1g": X1g, "X2g": X2g})
            Xg_pred = np.column_stack([X1g.ravel(), X2g.ravel()])
            if not is_multiclass:
                p_plane_hist = np.zeros((steps, X1g.shape[0], X1g.shape[1]), dtype=float)
            else:
                p_surfaces_hist = np.zeros((steps, X1g.shape[0], X1g.shape[1], K), dtype=float)

        loss_hist = np.zeros(steps, dtype=float)
        w_hist = b_hist = None
        # Coefficients live in the model's own feature space: u = φ(x) for a
        # pipeline that expands features (for example PolynomialFeatures).
        coefficient_dimension = int(np.asarray(replay_adapter.transform_X(X[:1])).reshape(1, -1).shape[1])

        # Initialize history stores based on multiclass or binary
        theta0 = replay_adapter.extract_logistic_theta(d_expected=coefficient_dimension)
        if theta0:
            if theta0["task"] == "binary":
                w_hist = np.zeros((steps, coefficient_dimension), dtype=float)
                b_hist = np.zeros(steps, dtype=float)
                w_hist[0] = theta0["w"]
                b_hist[0] = theta0["b"]
            else:
                w_hist = np.zeros((steps, coefficient_dimension, K), dtype=float)
                b_hist = np.zeros((steps, K), dtype=float)
                w_hist[0] = theta0["W"]
                b_hist[0] = theta0["b"]

        def _record_step(t, adapter_inst):
            nonlocal w_hist, b_hist
            Pt = adapter_inst.predict_proba(X, classes)
            if not is_multiclass:
                loss_hist[t] = _binary_log_loss_from_p(Pt[:, 1], (y == classes[1]).astype(float))
            else:
                loss_hist[t] = _multiclass_cross_entropy(Pt, y, classes)

            if Xg_pred is not None:
                gt = adapter_inst.predict_proba(Xg_pred, classes)
                if d == 1 and not is_multiclass:
                    p_line_hist[t] = gt[:, 1]
                elif d == 1 and is_multiclass:
                    p_curves_hist[t] = gt
                elif d == 2 and not is_multiclass:
                    p_plane_hist[t] = gt[:, 1].reshape(X1g.shape)
                elif d == 2 and is_multiclass:
                    p_surfaces_hist[t] = gt.reshape(X1g.shape[0], X1g.shape[1], K)

            thetat = adapter_inst.extract_logistic_theta(d_expected=coefficient_dimension)
            if thetat and w_hist is not None:
                if thetat["task"] == "binary":
                    w_hist[t] = thetat["w"]
                    b_hist[t] = thetat["b"]
                else:
                    w_hist[t] = thetat["W"]
                    b_hist[t] = thetat["b"]

        _record_step(0, replay_adapter)
        _run_replay(replay_adapter, X, y, positions, zero_initialized, _record_step)

        # Close the explanatory replay with the exact supplied estimator.
        # This endpoint is labeled separately from the reconstructed states.
        _record_step(steps - 1, adapter)

        scaler_params = replay_adapter.get_scaler_params()
        coefficient_space = config.display_space
        if replay_adapter.is_pipeline and len(replay_adapter.estimator.steps) > 1 and not any(
            value is not None for value in scaler_params
        ):
            coefficient_space = "transformed"
        return {
            "history_kind": "iterative",
            "history_source": "replayed",
            "source_detail": source_detail,
            "state_origins": state_origins,
            "step_indices": np.arange(1, steps + 1, dtype=int),
            "classes": classes,
            "is_multiclass": is_multiclass,
            "probability_link": probability_link,
            "loss_hist": loss_hist,
            "grid": grid,
            "p_line_hist": p_line_hist,
            "p_plane_hist": p_plane_hist,
            "p_curves_hist": p_curves_hist,
            "p_surfaces_hist": p_surfaces_hist,
            "w_hist_learned": w_hist,
            "b_hist_learned": b_hist,
            "scaler_params": scaler_params,
            "coefficient_space": coefficient_space,
        }


def _start_replay(adapter: BaseModelAdapter, X: np.ndarray, y: np.ndarray):
    """Clone the estimator for replay and place it at its initial parameters.

    The clone is fitted for one epoch only to fit pipeline preprocessing and
    discover shapes and classes. When the documented initialization is known
    (zero coefficients for scikit-learn's stochastic linear estimators), the
    clone is reset to it so state 0 shows the parameters before any update.
    """
    replay_adapter = adapter.clone_for_replay()
    with warnings.catch_warnings():
        # The one-epoch fit only prepares preprocessing, shapes, and classes;
        # it is not a failed user fit. Suppress only this expected warning.
        warnings.simplefilter("ignore", ConvergenceWarning)
        replay_adapter.fit(X, y)
    zero_initialized = bool(getattr(replay_adapter, "zero_initial_parameters", lambda: False)())
    return replay_adapter, zero_initialized


def _reported_epochs(adapter: BaseModelAdapter):
    """Return the estimator-reported number of epochs, when it is known."""
    value = getattr(adapter.final_estimator, "n_iter_", None)
    if value is None:
        return None
    values = np.asarray(value)
    if values.size == 0:
        return None
    try:
        epochs = int(np.max(values.astype(int)))
    except (TypeError, ValueError):
        return None
    return epochs if epochs > 0 else None


def _replay_schedule(adapter: BaseModelAdapter, n_samples: int, steps: int, zero_initialized: bool):
    """Place the intermediate replay checkpoints along the per-sample update sequence.

    The replay covers exactly the estimator-reported number of epochs
    (``n_iter_``). Checkpoints are spread evenly over the ``epochs * n``
    per-sample updates, so asking for more checkpoints than epochs splits an
    epoch into contiguous mini-batches instead of training for extra epochs.
    Without ``n_iter_``, one epoch is replayed per checkpoint.
    """
    n_samples = max(int(n_samples), 1)
    checkpoints = max(0, int(steps) - 2)
    consumed_epochs = 0 if zero_initialized else 1
    reported = _reported_epochs(adapter)
    if reported is not None:
        epochs = reported
        epoch_source = "estimator_n_iter_"
    else:
        epochs = checkpoints + consumed_epochs
        epoch_source = "one_epoch_per_checkpoint"
    remaining_updates = max(0, epochs - consumed_epochs) * n_samples
    if checkpoints:
        positions = np.rint(np.arange(1, checkpoints + 1) * remaining_updates / checkpoints).astype(int)
    else:
        positions = np.zeros(0, dtype=int)
    consumed_updates = consumed_epochs * n_samples
    checkpoint_epochs = [0.0 if zero_initialized else 1.0]
    checkpoint_epochs += [round((consumed_updates + int(p)) / n_samples, 4) for p in positions]
    detail = {
        "initial_state": "zero_initialization" if zero_initialized else "first_replay_epoch",
        "replayed_epochs": int(epochs),
        "epoch_source": epoch_source,
        "updates_per_epoch": n_samples,
        "replay_checkpoint_epochs": checkpoint_epochs,
    }
    return positions, detail


def _run_replay(replay_adapter, X, y, positions, zero_initialized: bool, record_step) -> None:
    """Advance the replay through contiguous per-sample updates and record checkpoints.

    Replay runs with ``shuffle=False``, so consecutive ``partial_fit`` calls on
    contiguous slices apply the same ordered per-sample updates as whole
    epochs; slicing only adds observation points.
    """
    Xt = replay_adapter.transform_X(X) if replay_adapter.is_pipeline else X
    y_values = np.asarray(y)
    n_samples = y_values.shape[0]
    classes = None
    if zero_initialized:
        classes = replay_adapter.classes
        # Discard the preparation epoch: the next update starts from the
        # zero initialization recorded as state 0.
        replay_adapter.restart_final_estimator()

    def _rows(values, start, stop):
        return values.iloc[start:stop] if hasattr(values, "iloc") else values[start:stop]

    cursor = 0
    for checkpoint, target in enumerate(positions, start=1):
        try:
            while cursor < int(target):
                start = cursor % n_samples
                stop = min(n_samples, start + int(target) - cursor)
                replay_adapter.partial_fit(_rows(Xt, start, stop), y_values[start:stop], classes=classes)
                cursor += stop - start
        except Exception as error:
            raise RuntimeError(
                f"Incremental replay failed at checkpoint {checkpoint + 1}; no repeated-fit fallback was used."
            ) from error
        record_step(checkpoint, replay_adapter)


def _replay_source_detail(original_adapter: BaseModelAdapter, replay_adapter: BaseModelAdapter) -> dict:
    """Return only replay parameters that the cloned estimator actually exposes."""
    names = ("random_state", "learning_rate", "eta0", "max_iter", "shuffle", "tol", "warm_start")
    original = original_adapter.final_estimator
    replay = replay_adapter.final_estimator
    original_parameters = original.get_params(deep=False) if hasattr(original, "get_params") else {}
    replay_parameters = replay.get_params(deep=False) if hasattr(replay, "get_params") else {}
    return {
        "estimator": original.__class__.__name__,
        "original_parameters": {name: original_parameters[name] for name in names if name in original_parameters},
        "effective_replay_parameters": {name: replay_parameters[name] for name in names if name in replay_parameters},
    }
