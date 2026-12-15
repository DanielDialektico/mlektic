"""Readable neural graph, representation, loss slice and compact explanation (audit B9–B11, B13)."""

import numpy as np
import pytest

from mlektic import (
    TorchTrainingRecorder,
    explain_nn_prediction,
    visualize_nn_graph,
    visualize_nn_loss_landscape,
    visualize_nn_representation,
)
from mlektic.visualization.design import figure_width_for
from mlektic.visualization.neural.graph import EDGE_COLOR_GAMMA, _readable_ratio, _readable_weight_colorscale
from mlektic.visualization.neural.landscape import automatic_grid_size
from mlektic.visualization.neural.math_view import _derivation_budget, _displayed_characters
from mlektic.visualization.neural.representation import _inside_data_hull

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def xor_network():
    rng = np.random.default_rng(3)
    torch.manual_seed(3)
    X = torch.tensor(rng.normal(0, 1, (80, 2)), dtype=torch.float32)
    y = ((X[:, 0] * X[:, 1]) > 0).float().unsqueeze(1)
    model = torch.nn.Sequential(torch.nn.Linear(2, 6), torch.nn.Tanh(), torch.nn.Linear(6, 1))
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    recorder = TorchTrainingRecorder(model, optimizer=optimizer, loss_fn=criterion, record_every=5)
    for step in range(60):
        optimizer.zero_grad()
        prediction = model(X)
        loss = criterion(prediction, y)
        loss.backward()
        optimizer.step()
        recorder.record(step=step + 1, loss=loss, predictions=prediction, targets=y, task="classification")
    recorder.close()
    return model, X, y, criterion, recorder.to_history()


# B9: a symmetric, readable edge scale and a compact header.


def test_edge_colours_use_a_symmetric_square_root_scale(xor_network):
    model, X, _y, _criterion, history = xor_network
    figure = visualize_nn_graph(model, X[0], history, max_frames=6)
    scale = figure.layout.meta["mlektic_neural_evolution"]["edge_scale"]
    assert scale["symmetric"] is True
    assert scale["minimum"] == pytest.approx(-scale["maximum"])
    assert scale["color_gamma"] == EDGE_COLOR_GAMMA == 0.5
    # A weight at a tenth of the limit still shows about a third of its colour.
    assert _readable_ratio(0.1, 1.0) == pytest.approx(0.1**0.5)
    assert _readable_ratio(-1.0, 1.0) == pytest.approx(-1.0)
    colorbar = next(trace for trace in figure.data if trace.marker and trace.marker.colorbar and trace.marker.cmin)
    assert colorbar.marker.cmin == pytest.approx(scale["minimum"])
    assert colorbar.marker.cmax == pytest.approx(scale["maximum"])


def test_the_colourbar_is_the_edge_colour_function():
    scale = _readable_weight_colorscale(2.0)
    assert scale[0][0] == 0.0 and scale[-1][0] == 1.0
    middle = scale[len(scale) // 2]
    assert middle[0] == pytest.approx(0.5)
    # Stops are sampled from the same mapping the edges use, so the gradient
    # is steep near zero: a quarter of the way up already shows half the colour.
    assert scale[len(scale) // 4][1] != scale[0][1]


def test_the_graph_header_has_no_empty_band(xor_network):
    model, X, _y, _criterion, history = xor_network
    figure = visualize_nn_graph(model, X[0], history, max_frames=6)
    assert figure.layout.margin.t == 115
    assert figure.layout.height == 710


def test_graph_controls_with_a_bottom_panel_share_the_slider_row(xor_network):
    model, X, _y, _criterion, history = xor_network
    figure = visualize_nn_graph(model, X[0], history, max_frames=6, show_loss_panel=True)
    menu, slider = figure.layout.updatemenus[0], figure.layout.sliders[0]
    assert menu.y == pytest.approx(slider.y) == pytest.approx(0.375)
    assert slider.x == pytest.approx(0.27)


# B10: per-axis scaling of projected stages and a boundary limited to the data.


def test_projected_stages_fill_both_axes(xor_network):
    model, X, y, _criterion, history = xor_network
    figure = visualize_nn_representation(model, X, history, targets=y)
    projections = figure.layout.meta["mlektic_neural_representation"]["projections"]
    readout = next(i for i, note in enumerate(projections) if note.startswith("horizontal: readout"))
    assert projections[readout].endswith("axes scaled separately")
    frame = figure.frames[readout]
    # Frame data follow the figure's traces by position.
    classes = [i for i, trace in enumerate(figure.data) if "class" in str(trace.name)]
    xs = np.concatenate([np.asarray(frame.data[i].x, dtype=float) for i in classes])
    ys = np.concatenate([np.asarray(frame.data[i].y, dtype=float) for i in classes])
    assert np.ptp(xs) > 0.8 and np.ptp(ys) > 0.8
    # The input plane and the affine image of the plane keep one factor.
    assert not projections[0].endswith("axes scaled separately")
    assert not projections[1].endswith("axes scaled separately")


def test_boundary_points_stay_inside_the_grown_data_hull():
    data = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
    points = np.array([[0.5, 0.5], [1.04, 0.5], [1.2, 0.5], [-0.3, -0.3]])
    assert _inside_data_hull(points, data).tolist() == [True, True, False, False]
    collinear = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    assert _inside_data_hull(points, collinear).all()


# B11: the loss-slice resolution follows the cost of one evaluation.


def test_automatic_grid_size_follows_the_evaluation_cost():
    assert automatic_grid_size(200, 33) == 41
    assert automatic_grid_size(60_000, 100_000) == 23
    sizes = [automatic_grid_size(n, 1_000) for n in (100, 1_000, 3_000, 10_000)]
    assert sizes == sorted(sizes, reverse=True)
    assert all(size % 2 == 1 for size in sizes)


def test_the_loss_slice_records_its_grid(xor_network):
    model, X, y, criterion, history = xor_network
    automatic = visualize_nn_loss_landscape(model, X, y, criterion, history, max_frames=3)
    meta = automatic.layout.meta["mlektic_neural_loss_slice"]
    assert (meta["grid_size"], meta["grid_mode"]) == (41, "automatic")
    assert np.asarray(automatic.data[0].z).shape == (41, 41)
    fixed = visualize_nn_loss_landscape(model, X, y, criterion, history, grid_size=15, max_frames=3)
    assert fixed.layout.meta["mlektic_neural_loss_slice"]["grid_mode"] == "fixed"
    with pytest.raises(ValueError, match="or None for automatic"):
        visualize_nn_loss_landscape(model, X, y, criterion, history, grid_size=7)


# B13: a compact explanation fits its width.


@pytest.fixture(scope="module")
def wide_valued_network():
    torch.manual_seed(0)
    X = torch.tensor(np.random.default_rng(1).normal(150, 40, (40, 3)), dtype=torch.float32)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
    return model, X[0]


def _card_font(figure, needle):
    return next(a.font.size for a in figure.layout.annotations if needle in str(a.text))


def test_compact_explanations_fit_their_width(wide_valued_network):
    model, query = wide_valued_network
    compact = explain_nn_prediction(model, query, size="compact")
    default = explain_nn_prediction(model, query)
    # Height stays: the derivation rows sit at fixed paper heights.
    assert compact.layout.height == default.layout.height == 720
    assert compact.layout.meta["mlektic_layout"]["fixed_height"] is True
    # Exact rows wider than the compact column give way to the vector form.
    compact_text = " ".join(str(a.text) for a in compact.layout.annotations)
    default_text = " ".join(str(a.text) for a in default.layout.annotations)
    assert r"z^{(1)}_{4}&=" in default_text
    assert r"z^{(1)}_{4}&=" not in compact_text
    assert r"\mathbf{z}^{(1)}&=\Theta^{(1)}" in compact_text
    # The Input card shrinks its text to stay in its frame; the default keeps 14 px.
    assert _card_font(compact, r"\mathbf{x}=") < 14
    assert _card_font(default, r"\mathbf{x}=") == 14
    # The model formula moves right of the stage buttons only when they would meet.
    assert compact.layout.annotations[0].x > 0.5
    assert default.layout.annotations[0].x == 0.5


def test_width_budgets():
    assert figure_width_for("default") is None
    assert figure_width_for("compact") == 820
    assert figure_width_for("compact", 1200) == 1200
    with pytest.raises(ValueError):
        figure_width_for("huge")
    assert _derivation_budget(None) is None
    assert _derivation_budget(820) < _derivation_budget(1000)
    row = r"z^{(1)}_{1}&=(-0.5097)(0.5000)+(0.5110)(1.2000)+(-0.4566)=-0.0982"
    assert 50 <= _displayed_characters(row) <= 65
