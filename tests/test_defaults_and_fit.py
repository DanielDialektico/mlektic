"""Versioned default changes: fitting the container, and the defaults for B2-B4."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.linear_model import LinearRegression, LogisticRegression, SGDRegressor

from mlektic import visualize_logistic, visualize_lr
from mlektic.visualization.controls import figure_style_script
from mlektic.visualization.fit import MINIMUM_SCALE, fit_width_script, fits_width


@pytest.fixture
def simple_linear():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, (40, 1))
    y = 2.0 * X[:, 0] + 1.0 + rng.normal(0, 1, 40)
    return SGDRegressor(max_iter=20, random_state=0).fit(X, y), X, y


def test_figures_fit_their_container_by_default(simple_linear):
    model, X, y = simple_linear
    figure = visualize_lr(model, X, y, steps=6, max_frames=6)
    assert figure.layout.meta["mlektic_visual"]["fit_width"] is True
    assert fits_width(figure)
    script = figure_style_script(figure)
    assert "__mlekticFit" in script and "scale(" in script
    assert f"s>={MINIMUM_SCALE}" in script
    # The figure's own width is unchanged: the page scales it, Python does not.
    assert figure.layout.width == 1100


def test_fit_width_can_be_turned_off_and_yields_to_responsive(simple_linear):
    model, X, y = simple_linear
    exact = visualize_lr(model, X, y, steps=6, max_frames=6, fit_width=False)
    assert exact.layout.meta["mlektic_visual"]["fit_width"] is False
    assert fit_width_script(exact) == ""
    assert "__mlekticFit" not in (figure_style_script(exact) or "")
    responsive = visualize_lr(model, X, y, steps=6, max_frames=6, responsive=True)
    assert fit_width_script(responsive) == ""


def test_fit_width_is_validated(simple_linear):
    model, X, y = simple_linear
    with pytest.raises(TypeError, match="fit_width"):
        visualize_lr(model, X, y, steps=4, fit_width="yes")


def test_logistic_defaults_show_loss_regions_and_decision_point():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 2, (60, 1))
    y = (x[:, 0] > 0.3).astype(int)
    one_input = visualize_logistic(LogisticRegression().fit(x, y), x, y, steps=6)
    assert any(trace.name and "log-loss" in trace.name.lower() for trace in one_input.data)
    assert "mlektic_decision_point" in one_input.layout.meta

    X3, y3 = make_blobs(90, centers=3, random_state=4)
    multiclass = visualize_logistic(LogisticRegression(max_iter=500).fit(X3, y3), X3, y3, steps=6)
    assert [trace.type for trace in multiclass.data[1:4]] == ["contour"] * 3

    X2, y2 = make_blobs(90, centers=2, random_state=4)
    binary = visualize_logistic(LogisticRegression().fit(X2, y2), X2, y2, steps=6)
    assert any(trace.type == "surface" for trace in binary.data)


def test_linear_diagnostics_follow_the_number_of_inputs():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.0, -2.0, 0.5] + 0.3
    assert "mlektic_diagnostics" in visualize_lr(LinearRegression().fit(X, y), X, y, steps=4).layout.meta
    X2 = X[:, :2]
    two = visualize_lr(LinearRegression().fit(X2, y), X2, y, steps=4)
    assert "mlektic_diagnostics" not in two.layout.meta
