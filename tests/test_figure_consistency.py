"""One control order, one precision, explanations that open filled, shared timeline ticks (audit B5–B8)."""

import numpy as np
import plotly.graph_objects as go
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, SGDRegressor

from mlektic import explain_logistic_prediction, explain_lr_prediction, visualize_logistic, visualize_lr
from mlektic.visualization.controls import figure_style_script
from mlektic.visualization.stages import open_at_stage
from mlektic.visualization.timeline import (
    TIMELINE_META_KEY,
    align_timeline_ticks,
    slider_label_stride,
    timeline_positions,
)

RNG = np.random.default_rng(11)
X1 = np.linspace(-2, 2, 60).reshape(-1, 1)
Y1 = 1.5 + 2.2 * X1[:, 0] + RNG.normal(0, 0.3, 60)


def _texts(figure):
    texts = [str(a.text) for a in figure.layout.annotations or ()]
    for trace in figure.data:
        if getattr(trace, "mode", None) == "text" and trace.text is not None:
            texts.extend(str(t) for t in np.ravel(trace.text))
    return " ".join(texts)


# B5: explanations open on the Output stage.


@pytest.mark.parametrize("query", [[[1.25]], [[5.0]]])
def test_linear_explanations_open_with_every_card_filled(query):
    figure = explain_lr_prediction(LinearRegression().fit(X1, Y1), X1, Y1, x_query=query)
    menu = figure.layout.updatemenus[0]
    assert menu.buttons[menu.active].label == "Output"
    output = menu.buttons[[b.label for b in menu.buttons].index("Output")]
    assert len(figure.layout.annotations) == len(output.args[1]["annotations"])
    assert r"\hat{y}" in _texts(figure)
    prediction = next(trace for trace in figure.data if trace.name == "Prediction")
    assert prediction.visible is not False


def test_logistic_explanations_open_on_output():
    X = RNG.normal(size=(80, 2))
    y = (X[:, 0] - X[:, 1] > 0).astype(int)
    figure = explain_logistic_prediction(LogisticRegression().fit(X, y), X, y, x_query=[[0.3, -0.2]])
    menu = figure.layout.updatemenus[0]
    assert menu.buttons[menu.active].label == "Output"
    assert r"\sigma" in _texts(figure)


def test_reset_still_clears_the_cards():
    figure = explain_lr_prediction(LinearRegression().fit(X1, Y1), X1, Y1, x_query=[[1.25]])
    reset = next(b for b in figure.layout.updatemenus[0].buttons if b.label == "Reset")
    bodies = [a["text"] for a in reset.args[1]["annotations"] if "aligned" in str(a["text"])]
    assert not bodies


def test_open_at_stage_without_the_button_changes_nothing():
    figure = go.Figure(layout={"updatemenus": [{"buttons": [{"label": "Play", "method": "animate", "args": [None]}]}]})
    before = figure.to_plotly_json()
    assert open_at_stage(figure) is None
    assert figure.to_plotly_json() == before


# B7: one precision, driven by dec.


@pytest.mark.parametrize("dec", [3, 4])
def test_metric_cards_follow_dec(dec):
    figure = visualize_lr(SGDRegressor(random_state=0).fit(X1, Y1), X1, Y1, steps=12, dec=dec)
    cards = [t for trace in figure.data if getattr(trace, "mode", None) == "text" for t in np.ravel(trace.text)]
    numbers = [str(card).rsplit("= ", 1)[-1] for card in cards if "<b>" in str(card)]
    assert numbers and all(len(n.split(".")[1]) == dec for n in numbers)


def test_logistic_loss_card_follows_dec():
    X = RNG.normal(size=(90, 1))
    y = (X[:, 0] > 0).astype(int)
    figure = visualize_logistic(LogisticRegression().fit(X, y), X, y, steps=8, show_loss=True, dec=3)
    text = " ".join(str(frame.layout.annotations) for frame in figure.frames[-1:]) + _texts(figure)
    assert "Log-loss" in text
    import re

    loss_numbers = re.findall(r"Log-loss</b>[^0-9-]*(-?\d+\.\d+)", text)
    assert loss_numbers and all(len(n.split(".")[1]) == 3 for n in loss_numbers)


def test_explanations_keep_trailing_zeros():
    figure = explain_lr_prediction(LinearRegression().fit(X1, Y1), X1, Y1, x_query=[[1.25]])
    assert "x_1 &= 1.2500" in _texts(figure)


def test_neural_training_line_has_one_precision():
    from mlektic.visualization.neural.training import _metric_annotation

    text = _metric_annotation(5, 0.674401, [("accuracy", 0.58)])["text"]
    assert r"\mathcal{L}=0.6744" in text and r"\mathrm{accuracy}=0.5800" in text


# B8: loss-axis ticks are labels the slider shows.


def test_timeline_positions_are_slider_labels_and_the_final_state():
    assert timeline_positions(30, 2) == [0, 4, 8, 12, 16, 20, 24, 29]  # 28 would crowd 29
    assert timeline_positions(41, 5) == [0, 10, 20, 30, 40]
    assert timeline_positions(5, 1) == [0, 1, 2, 3, 4]
    positions = timeline_positions(100, 3)
    assert all(p % 3 == 0 for p in positions[:-1]) and positions[-1] == 99
    assert len(timeline_positions(100, 1)) <= 9
    assert timeline_positions(1, 1) == [0] and timeline_positions(0, 1) == []


@pytest.mark.parametrize("estimator", [SGDRegressor(max_iter=200, random_state=7), LinearRegression()])
def test_loss_axis_ticks_are_slider_labels(estimator):
    figure = visualize_lr(estimator.fit(X1, Y1), X1, Y1, steps=30)
    slider = figure.layout.sliders[0]
    labels = [step.label for step in slider.steps]
    stride = slider_label_stride(figure, slider)
    axis = figure.layout.xaxis2
    assert figure.layout.meta[TIMELINE_META_KEY]["axes"] == ["xaxis2"]
    # Every tick but the final state is a step the slider labels.
    assert all(position % stride == 0 for position in axis.tickvals[:-1])
    assert axis.tickvals[-1] == len(labels) - 1
    assert list(axis.ticktext) == [labels[position] for position in axis.tickvals]
    assert len(axis.tickvals) <= 9


def test_the_browser_corrects_the_ticks_with_the_measured_stride():
    figure = visualize_lr(LinearRegression().fit(X1, Y1), X1, Y1, steps=30)
    script = figure_style_script(figure)
    assert "labelStride" in script and TIMELINE_META_KEY in script and "Plotly.relayout" in script


def test_figures_without_a_timeline_get_no_tick_script():
    figure = go.Figure()
    assert align_timeline_ticks(figure) == {}
    assert figure_style_script(figure) is None or "labelStride" not in figure_style_script(figure)


# The ND loss legend sits inside the loss panel, clear of its tick labels.


def test_nd_loss_legend_sits_inside_the_loss_panel():
    X, y = make_regression(n_samples=120, n_features=6, noise=10, random_state=2)
    figure = visualize_lr(Ridge().fit(X, y), X, y, steps=12)
    legend = figure.layout.legend
    bottom, top = figure.layout.yaxis2.domain
    left, right = figure.layout.xaxis2.domain
    assert bottom < legend.y <= top
    assert left < legend.x <= right
