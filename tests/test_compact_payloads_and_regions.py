"""Compact 2D frame payloads (audit C1) and the multiclass regions view (audit B2)."""

import json

import numpy as np
import plotly
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from mlektic import visualize_logistic, visualize_lr

BINARY_ARRAYS = int(plotly.__version__.split(".", 1)[0]) >= 6


@pytest.fixture(scope="module")
def iris_2d():
    X, y = load_iris(return_X_y=True)
    X = X[:, 2:]
    return LogisticRegression(max_iter=500).fit(X, y), X, y


def _binary_2d():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 2))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    return LogisticRegression().fit(X, y), X, y


def _plane():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(80, 2))
    y = 1.0 + X @ np.array([1.5, -0.8]) + rng.normal(0, 0.3, 80)
    return LinearRegression().fit(X, y), X, y


def _surface_payloads(figure):
    return [trace for frame in figure.frames for trace in frame.data if trace.type in {"surface", "contour"}]


# --- C1: frames carry only the moving values ---


@pytest.mark.parametrize("kind", ["multiclass", "binary", "plane"])
@pytest.mark.parametrize("show_loss", [False, True])
def test_animated_surfaces_send_only_z_in_frames(kind, show_loss, iris_2d):
    if kind == "multiclass":
        model, X, y = iris_2d
        figure = visualize_logistic(model, X, y, steps=6, show_loss=show_loss, probability_view="surfaces")
    elif kind == "binary":
        model, X, y = _binary_2d()
        figure = visualize_logistic(model, X, y, steps=6, show_loss=show_loss)
    else:
        model, X, y = _plane()
        figure = visualize_lr(model, X, y, steps=6, show_loss=show_loss)

    payloads = _surface_payloads(figure)
    assert payloads, "every frame still updates its surfaces"
    for trace in payloads:
        assert trace.x is None and trace.y is None, "the grids stay on the base trace"
        if BINARY_ARRAYS:
            assert np.asarray(trace.z).dtype == np.float32
    base = [trace for trace in figure.data if trace.type == "surface"]
    assert all(trace.x is not None and trace.y is not None for trace in base)


def test_multiclass_frames_leave_the_static_data_points_out(iris_2d):
    model, X, y = iris_2d
    figure = visualize_logistic(model, X, y, steps=6, probability_view="surfaces", show_loss=False)
    assert figure.data[0].type == "scatter3d"
    for frame in figure.frames:
        assert 0 not in frame.traces
        assert [trace.type for trace in frame.data] == ["surface"] * 3


def test_multiclass_2d_payload_is_a_fraction_of_the_float64_grids(iris_2d):
    model, X, y = iris_2d
    figure = visualize_logistic(model, X, y, steps=60, probability_view="surfaces")
    surface = next(trace for trace in figure.data if trace.type == "surface")
    cells = np.asarray(surface.z).size
    # Before: every frame repeated x, y and z for each of the three classes.
    float64_grids = len(figure.frames) * 3 * 3 * cells * 8
    assert len(figure.to_json()) < 0.4 * float64_grids


def test_compact_values_keep_the_displayed_probabilities(iris_2d):
    model, X, y = iris_2d
    history_figure = visualize_logistic(model, X, y, steps=6, probability_view="surfaces", show_loss=False)
    final = np.stack([np.asarray(trace.z, dtype=float) for trace in history_figure.frames[-1].data], axis=-1)
    grid_x = np.asarray(history_figure.data[1].x, dtype=float)
    grid_y = np.asarray(history_figure.data[1].y, dtype=float)
    expected = model.predict_proba(np.column_stack([grid_x.ravel(), grid_y.ravel()])).reshape(final.shape)
    np.testing.assert_allclose(final, expected, atol=1e-6)


# --- B2: the regions view ---


def test_regions_view_draws_one_region_per_class_with_exact_margins(iris_2d):
    model, X, y = iris_2d
    figure = visualize_logistic(model, X, y, steps=6, probability_view="regions")

    assert "scene" not in figure.to_plotly_json()["layout"]
    assert figure.data[0].type == "scatter" and figure.data[0].name == "Data"
    contours = list(figure.data[1:4])
    assert [trace.type for trace in contours] == ["contour"] * 3
    assert [trace.name for trace in contours] == ["Class 0", "Class 1", "Class 2"]
    for trace in contours:
        assert trace.contours.start == 0.0 and trace.contours.end == 0.0
        assert trace.contours.coloring == "heatmap"
        assert trace.zmin == 0.0 and trace.zmax == 1.0

    grid = np.column_stack([a.ravel() for a in np.meshgrid(contours[0].x, contours[0].y)])
    probabilities = model.predict_proba(grid)
    last = figure.frames[-1]
    assert list(last.traces) == [1, 2, 3]
    margins = np.stack([np.asarray(trace.z, dtype=float).ravel() for trace in last.data], axis=-1)
    for k in range(3):
        others = np.delete(probabilities, k, axis=1).max(axis=1)
        np.testing.assert_allclose(margins[:, k], probabilities[:, k] - others, atol=1e-6)
    # Exactly one class has a positive margin wherever the argmax is unique.
    winners = (margins > 1e-9).sum(axis=1)
    assert np.all(winners <= 1)
    np.testing.assert_array_equal(np.argmax(margins, axis=1), np.argmax(probabilities, axis=1))


def test_regions_view_keeps_the_equations_and_the_loss_panel(iris_2d):
    model, X, y = iris_2d
    surfaces = visualize_logistic(model, X, y, steps=6, show_loss=True, probability_view="surfaces")
    regions = visualize_logistic(model, X, y, steps=6, show_loss=True, probability_view="regions")
    math = lambda figure: [a.text for a in figure.layout.annotations if "$" in str(a.text)]  # noqa: E731
    assert math(surfaces) == math(regions)
    loss = next(trace for trace in regions.data if trace.name == "Log-loss")
    assert loss.legend == "legend2" and loss.xaxis == "x4"
    assert any(a.text == "<b>Most probable class</b>" for a in regions.layout.annotations)


def test_regions_view_supports_class_focus_and_polynomial_pipelines(iris_2d):
    model, X, y = iris_2d
    focused = visualize_logistic(model, X, y, steps=4, probability_view="regions", class_focus=1)
    assert [trace.visible for trace in focused.data[1:4]] == [False, True, False]

    poly = make_pipeline(PolynomialFeatures(2), LogisticRegression(max_iter=2000)).fit(X, y)
    figure = visualize_logistic(poly, X, y, steps=4, probability_view="regions")
    assert [trace.type for trace in figure.data[1:4]] == ["contour"] * 3


def test_skins_recolour_regions_and_class_coded_points(iris_2d):
    model, X, y = iris_2d
    classic = visualize_logistic(model, X, y, steps=4, probability_view="regions", theme="classic")
    skinned = visualize_logistic(model, X, y, steps=4, probability_view="regions")
    assert classic.data[1].colorscale != skinned.data[1].colorscale
    for trace in skinned.data[1:4]:
        assert trace.colorscale[0][1].endswith(",0.0)"), "transparent at the decision boundary"
    assert skinned.data[0].marker.cmin == -0.5 and skinned.data[0].marker.cmax == 2.5


def test_regions_view_is_the_default_and_validated(iris_2d):
    model, X, y = iris_2d
    assert visualize_logistic(model, X, y, steps=3).data[1].type == "contour"
    assert visualize_logistic(model, X, y, steps=3, probability_view="surfaces").data[1].type == "surface"
    with pytest.raises(ValueError, match="probability_view"):
        visualize_logistic(model, X, y, steps=3, probability_view="top")
    binary, Xb, yb = _binary_2d()
    with pytest.raises(ValueError, match="multiclass models with two inputs"):
        visualize_logistic(binary, Xb, yb, steps=3, probability_view="regions")


def test_regions_view_payload_is_json_serialisable_and_compact(iris_2d):
    model, X, y = iris_2d
    figure = visualize_logistic(model, X, y, steps=60, probability_view="regions")
    payload = json.loads(figure.to_json())
    assert all(set(trace) == {"type", "z"} for frame in payload["frames"] for trace in frame["data"])


def test_regions_with_the_loss_panel_animate_only_rasters_and_layout(iris_2d):
    """Plotly's own playback would blank the regions if frames also moved scatter traces."""
    model, X, y = iris_2d
    figure = visualize_logistic(model, X, y, steps=8)
    record = figure.layout.meta["mlektic_raster_frames"]
    assert record["converted_traces"]
    for frame in figure.frames:
        assert all(figure.data[index].type == "contour" for index in frame.traces)
        assert len(frame.layout.shapes) == len(figure.layout.shapes)
    for index in record["converted_traces"]:
        assert list(figure.data[index].x) == [None]
    play = figure.layout.updatemenus[0].buttons[0].args[1]
    assert play["transition"]["duration"] == 0
