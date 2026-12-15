"""The animated decision point x* of one-input binary logistic figures (audit B3)."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import mlektic as ml
from mlektic.visualization.logistic.binary_1d import (
    build_binary_simple_logistic_figure,
    decision_points,
)
from mlektic.visualization.skins import get_skin
from mlektic.visualization.skins.roles import DECISION_POINT_UID


def _data(seed=0, flip=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (120, 1))
    y = (X[:, 0] + rng.normal(0, 0.6, 120) > 0.4).astype(int)
    return X, (1 - y if flip else y)


def _exact(model, threshold):
    return (np.log(threshold / (1 - threshold)) - model.intercept_[0]) / model.coef_[0, 0]


def _decision_traces(traces):
    return [trace for trace in traces if trace.uid == DECISION_POINT_UID]


def _decision_labels(layout):
    return [annotation.text for annotation in layout.annotations or () if annotation.name == DECISION_POINT_UID]


def test_essential_figure_marks_the_decision_point_by_default():
    X, y = _data()
    model = LogisticRegression().fit(X, y)
    fig = ml.visualize_logistic(model, X, y, steps=8)
    assert _decision_traces(fig.data)
    assert fig.layout.meta["mlektic_decision_point"]["threshold"] == pytest.approx(0.5)
    assert any(_decision_labels(frame.layout) for frame in fig.frames)


@pytest.mark.parametrize(
    "kwargs, threshold",
    [({"detail": "academic"}, 0.5), ({"threshold": 0.7, "show_loss": True}, 0.7)],
)
def test_final_decision_point_is_the_exact_threshold_crossing(kwargs, threshold):
    X, y = _data()
    model = LogisticRegression().fit(X, y)
    fig = ml.visualize_logistic(model, X, y, steps=12, **kwargs)
    meta = fig.layout.meta["mlektic_decision_point"]
    assert meta["threshold"] == threshold
    assert meta["final"] == pytest.approx([_exact(model, threshold)], abs=1e-9)
    (trace,) = _decision_traces(fig.data)
    assert trace.showlegend is False
    assert _decision_labels(fig.frames[-1].layout) == [f"<i>x</i>* = {_exact(model, threshold):.4f}"]
    last = _decision_traces(fig.frames[-1].data)[0]
    assert last.x[:3] == pytest.approx([_exact(model, threshold)] * 3, abs=1e-9)
    assert last.y[1] == threshold


def test_decision_point_animates_with_a_constant_point_count():
    X, y = _data()
    fig = ml.visualize_logistic(LogisticRegression().fit(X, y), X, y, steps=12, detail="academic", show_loss=True)
    index = next(i for i, trace in enumerate(fig.data) if trace.uid == DECISION_POINT_UID)
    lengths = set()
    for frame in fig.frames:
        assert index in frame.traces
        lengths.add(len(frame.data[list(frame.traces).index(index)].x))
    assert lengths == {4}
    # The starting model is flat at p = 1/2 = τ: no single crossing, so no x* yet.
    first = _decision_traces(fig.frames[0].data)[0]
    assert all(value is None for value in first.x)


def test_scaled_pipeline_reports_x_star_in_raw_units():
    X, y = _data()
    X_raw = 3 * X + 5
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_raw, y)
    fig = ml.visualize_logistic(model, X_raw, y, detail="academic")
    scaler, logistic = model[0], model[-1]
    expected = scaler.mean_[0] + scaler.scale_[0] * (-logistic.intercept_[0] / logistic.coef_[0, 0])
    assert fig.layout.meta["mlektic_decision_point"]["final"] == pytest.approx([expected], abs=1e-9)


def test_polynomial_model_marks_every_crossing():
    X = np.linspace(-3, 3, 150).reshape(-1, 1)
    y = (np.abs(X[:, 0]) < 1.2).astype(int)
    model = make_pipeline(PolynomialFeatures(2), LogisticRegression(C=10)).fit(X, y)
    fig = ml.visualize_logistic(model, X, y, detail="academic")
    left, right = fig.layout.meta["mlektic_decision_point"]["final"]
    assert left == pytest.approx(-right, abs=1e-3)
    labels = [a for a in fig.frames[-1].layout.annotations if a.name == DECISION_POINT_UID]
    assert [a.xanchor for a in labels] == ["left", "right"]
    assert {len(_decision_traces(frame.data)[0].x) for frame in fig.frames} == {8}


def test_falling_curve_labels_to_the_left():
    X, y = _data(flip=True)
    model = LogisticRegression().fit(X, y)
    fig = ml.visualize_logistic(model, X, y, steps=10, detail="academic")
    (label,) = [a for a in fig.frames[-1].layout.annotations if a.name == DECISION_POINT_UID]
    assert label.xanchor == "right"
    assert fig.layout.meta["mlektic_decision_point"]["final"] == pytest.approx([_exact(model, 0.5)], abs=1e-9)


def test_decision_points_finds_grid_crossings_and_directions():
    x = np.linspace(-2, 2, 5)
    assert decision_points(x, np.full(5, 0.3), 0.5) == []
    assert decision_points(x, np.full(5, 0.5), 0.5) == []
    on_grid = decision_points(x, 1 / (1 + np.exp(-x)), 0.5)
    assert on_grid == [(0.0, 1)]
    falling = decision_points(x, 1 / (1 + np.exp(2 * (x - 0.3))), 0.5)
    assert len(falling) == 1 and falling[0][1] == -1
    assert falling[0][0] == pytest.approx(0.3, abs=1e-12)


@pytest.mark.parametrize("theme", ["editorial", "dusk"])
def test_skins_paint_the_decision_layer_in_the_text_colour(theme):
    X, y = _data()
    fig = ml.visualize_logistic(LogisticRegression().fit(X, y), X, y, steps=8, detail="academic", theme=theme)
    text = get_skin(theme).palette.text
    for traces in (fig.data, fig.frames[-1].data):
        trace = _decision_traces(traces)[0]
        assert trace.line.color == text
        assert trace.marker.color == text
    (label,) = [a for a in fig.frames[-1].layout.annotations if a.name == DECISION_POINT_UID]
    assert label.font.color == text


def test_decision_threshold_is_validated():
    with pytest.raises(ValueError, match="decision_threshold"):
        build_binary_simple_logistic_figure(
            np.array([0.0, 1.0]),
            np.array([0.0, 1.0]),
            w_hist=np.array([[1.0]]),
            b_hist=np.array([0.0]),
            decision_threshold=1.0,
        )
