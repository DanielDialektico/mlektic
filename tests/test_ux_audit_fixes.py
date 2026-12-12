"""Regression tests for the user-perspective animation audit (mejoras/14)."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import SGDClassifier, SGDRegressor

from mlektic import fit_history, fit_history_logistic


def _line_data():
    rng = np.random.default_rng(0)
    X = np.linspace(-2, 2, 80).reshape(-1, 1)
    y = 1.5 + 2.2 * X[:, 0] + rng.normal(0, 0.4, 80)
    return X, y


@pytest.mark.parametrize("steps", [10, 26, 100])
def test_replay_covers_exactly_the_reported_epochs(steps):
    X, y = _line_data()
    model = SGDRegressor(max_iter=200, random_state=7).fit(X, y)
    history = fit_history(model, X, y, steps=steps, smooth=None, max_frames=None, frame_step=1)

    detail = history["metadata"]["source_detail"]
    assert detail["replayed_epochs"] == model.n_iter_
    assert detail["epoch_source"] == "estimator_n_iter_"
    epochs = detail["replay_checkpoint_epochs"]
    assert len(epochs) == steps - 1
    assert epochs[0] == 0.0
    assert epochs[-1] == pytest.approx(model.n_iter_)
    assert np.all(np.diff(epochs) >= 0)


@pytest.mark.parametrize("steps", [10, 100])
def test_unshuffled_replay_reaches_the_fitted_estimator_without_a_jump(steps):
    X, y = _line_data()
    model = SGDRegressor(max_iter=200, random_state=7, shuffle=False).fit(X, y)
    history = fit_history(model, X, y, steps=steps, smooth=None, max_frames=None, frame_step=1)

    # The last replayed state and the exact fitted endpoint coincide.
    np.testing.assert_allclose(history["w_hist"][-2], model.coef_, rtol=1e-10)
    np.testing.assert_allclose(history["b_hist"][-2], model.intercept_[0], rtol=1e-10)


def test_many_checkpoints_do_not_over_train_past_the_fitted_endpoint():
    X, y = _line_data()
    model = SGDRegressor(max_iter=200, random_state=7).fit(X, y)
    history = fit_history(model, X, y, steps=100, smooth=None, max_frames=None, frame_step=1)

    raw = np.asarray(history["loss_raw"])
    # Previously the replay ran 99 epochs for a 23-epoch model and the loss
    # rose at the fitted endpoint.
    assert raw[-1] <= raw[-2] + 1e-9


def test_replay_starts_from_documented_zero_initialization():
    X, y = _line_data()
    model = SGDRegressor(max_iter=200, random_state=7).fit(X, y)
    history = fit_history(model, X, y, steps=12, smooth=None, max_frames=None, frame_step=1)

    assert history["metadata"]["source_detail"]["initial_state"] == "zero_initialization"
    np.testing.assert_allclose(history["w_hist"][0], 0.0)
    assert history["b_hist"][0] == 0.0
    np.testing.assert_allclose(history["loss_raw"][0], np.mean(y**2))


def test_multiclass_replay_starts_at_uniform_probabilities():
    iris = load_iris()
    X, y = iris.data[:, 2:], iris.target
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SGDClassifier(loss="log_loss", random_state=0).fit(X, y)
    history = fit_history_logistic(model, X, y, steps=12, smooth=None, max_frames=None, frame_step=1)

    np.testing.assert_allclose(history["loss_raw"][0], np.log(3))
    np.testing.assert_allclose(history["p_surfaces_hist"][0], 1 / 3)
    assert history["metadata"]["final_state_matches_estimator"] is True


def test_ema_display_ends_at_the_exact_fitted_loss():
    X, y = _line_data()
    model = SGDRegressor(max_iter=200, random_state=7).fit(X, y)
    history = fit_history(model, X, y, steps=100, max_frames=30, smooth="ema", smooth_beta=0.85)

    raw = np.asarray(history["loss_raw"])
    display = np.asarray(history["loss_display"])
    assert display[-1] == raw[-1]
    # Replayed states remain smoothed and the raw series is untouched.
    assert not np.allclose(display[:-1], raw[:-1])
    assert history["metadata"]["smoothing"]["fitted_endpoint"] == "exact"
    np.testing.assert_allclose(history["metrics_hist"]["Loss"][-1], raw[-1])


def test_linear_response_axis_names_the_observed_target():
    from sklearn.linear_model import LinearRegression

    from mlektic import visualize_lr

    X, y = _line_data()
    figure = visualize_lr(LinearRegression().fit(X, y), X, y, steps=4)
    assert figure.layout.yaxis.title.text == "y"
