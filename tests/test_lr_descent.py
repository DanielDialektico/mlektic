"""Simulated gradient descent on a one-input linear model's objective."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor

from mlektic import visualize_lr_descent
from mlektic.visualization.linear.descent import hessian, normal_equations, simulate_descent


@pytest.fixture
def line_data():
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 10, (50, 1))
    y = 2.5 * X[:, 0] + 4 + rng.normal(0, 2, 50)
    return X, y


def _meta(figure):
    return figure.layout.meta["mlektic_descent"]


@pytest.mark.parametrize("estimator", [LinearRegression(), Ridge(alpha=5.0)])
def test_the_drawn_minimum_is_the_estimators_solution(estimator, line_data):
    X, y = line_data
    model = estimator.fit(X, y)
    figure = visualize_lr_descent(model, X, y, steps=20)
    meta = _meta(figure)
    assert meta["simulated"] is True
    assert meta["estimator_matches_optimum"] is True
    np.testing.assert_allclose(meta["optimum"], [model.intercept_, model.coef_[0]], rtol=1e-8)
    star = next(trace for trace in figure.data if trace.uid == "DESCENT_OPTIMUM")
    assert star.x[0] == pytest.approx(model.intercept_)


def test_default_step_is_one_over_l_and_full_batch_descent_never_increases_j(line_data):
    X, y = line_data
    run = simulate_descent(X[:, 0], y, steps=60)
    lipschitz = np.linalg.eigvalsh(hessian(X[:, 0], 0.0)).max()
    assert run.learning_rate == pytest.approx(1.0 / lipschitz)
    assert np.all(np.diff(run.loss) <= 1e-12)
    assert not run.diverged


def test_scaled_features_reach_the_minimum_in_one_step(line_data):
    X, y = line_data
    figure = visualize_lr_descent(LinearRegression().fit(X, y), X, y, scale_features=True, steps=5)
    meta = _meta(figure)
    # Standardised inputs make the Hessian 2I, so η = 1/L jumps straight to θ*.
    assert meta["final_distance_to_optimum"] < 1e-10
    assert meta["feature_scaling"]["std"] == pytest.approx(X[:, 0].std())
    assert meta["estimator_matches_optimum"] is True
    assert meta["equal_axis_scale"] is True


def test_a_step_above_two_over_l_diverges_and_says_so(line_data):
    X, y = line_data
    figure = visualize_lr_descent(LinearRegression().fit(X, y), X, y, learning_rate=0.05, steps=40)
    meta = _meta(figure)
    assert meta["diverged"] is True
    assert meta["updates"] < 40
    assert "diverged" in figure.layout.title.text


def test_a_slowly_growing_full_batch_run_above_two_over_l_is_flagged(line_data):
    X, y = line_data
    lipschitz = np.linalg.eigvalsh(hessian(X[:, 0], 0.0)).max()
    run = simulate_descent(X[:, 0], y, learning_rate=2.02 / lipschitz, steps=10)
    assert run.loss[-1] < 1e8 * run.loss[0]
    assert run.diverged
    assert not simulate_descent(X[:, 0], y, learning_rate=1.98 / lipschitz, steps=10).diverged


def test_mini_batches_are_recorded_and_reproducible(line_data):
    X, y = line_data
    model = LinearRegression().fit(X, y)
    first = _meta(visualize_lr_descent(model, X, y, batch_size=8, steps=30, random_state=4))
    second = _meta(visualize_lr_descent(model, X, y, batch_size=8, steps=30, random_state=4))
    assert first["batch_size"] == 8
    assert first["final"] == second["final"]
    figure = visualize_lr_descent(model, X, y, batch_size=8, steps=10)
    assert r"|\mathcal{B}|=8" in figure.layout.annotations[1].text


def test_frames_carry_the_state_equation_and_draw_moving_parts_as_shapes(line_data):
    X, y = line_data
    figure = visualize_lr_descent(LinearRegression().fit(X, y), X, y, steps=12, max_frames=5)
    meta = _meta(figure)
    assert meta["displayed_iterations"] == [0, 3, 6, 9, 12]
    assert [frame.name for frame in figure.frames] == ["0", "3", "6", "9", "12"]
    assert figure.frames[-1].layout.annotations[2].text.startswith("$t=12:")
    # The level curves are a contour, so moving traces are shapes (see raster_frames).
    assert figure.layout.meta["mlektic_raster_frames"]["converted_traces"]
    assert all(len(frame.data) == 0 for frame in figure.frames)


def test_normal_equations_match_least_squares(line_data):
    X, y = line_data
    expected = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X[:, 0]]), y, rcond=None)[0]
    np.testing.assert_allclose(normal_equations(X[:, 0], y, 0.0), expected)


def test_inputs_are_validated(line_data):
    X, y = line_data
    model = LinearRegression().fit(X, y)
    with pytest.raises(ValueError, match="exactly one column"):
        visualize_lr_descent(model, np.column_stack([X, X]), y)
    with pytest.raises(TypeError, match="different objective"):
        visualize_lr_descent(SGDRegressor().fit(X, y), X, y)
    with pytest.raises(ValueError, match="fit_intercept"):
        visualize_lr_descent(LinearRegression(fit_intercept=False).fit(X, y), X, y)
    with pytest.raises(ValueError, match="learning_rate"):
        visualize_lr_descent(model, X, y, learning_rate=0)
    with pytest.raises(ValueError, match="start"):
        visualize_lr_descent(model, X, y, start=(1.0,))
