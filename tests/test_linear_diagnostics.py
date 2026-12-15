"""Diagnostic panels of multivariable linear figures (audit B4)."""

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import mlektic as ml
from mlektic.history.engine import PREDICTION_SAMPLE_POINTS
from mlektic.visualization.linear.multivar import DIAGNOSTIC_MAX_BARS, REFERENCE_SHAPE_NAME
from mlektic.visualization.skins import get_skin

DIAGNOSTIC_UIDS = ("DIAG_COEFFICIENTS", "DIAG_PREDICTIONS", "DIAG_RESIDUALS")


def _data(features=4, samples=150, seed=2):
    X, y = make_regression(n_samples=samples, n_features=features, noise=10, random_state=seed)
    return X, y


def _trace(traces, uid):
    return next(trace for trace in traces if trace.uid == uid)


def test_diagnostics_are_on_by_default_and_can_be_turned_off():
    X, y = _data()
    assert "mlektic_diagnostics" in ml.visualize_lr(Ridge().fit(X, y), X, y).layout.meta
    fig = ml.visualize_lr(Ridge().fit(X, y), X, y, show_diagnostics=False)
    assert "mlektic_diagnostics" not in fig.layout.meta
    assert not [trace for trace in fig.data if trace.uid in DIAGNOSTIC_UIDS]
    assert fig.layout.height == 640


@pytest.mark.parametrize("display_space", ["original", "scaled"])
def test_prediction_sample_matches_the_estimator(display_space):
    X, y = _data(features=3)
    X = X * [1.0, 10.0, 100.0] + [0.0, 5.0, 50.0]
    model = make_pipeline(StandardScaler(), SGDRegressor(random_state=0)).fit(X, y)
    history = ml.fit_history(model, X, y, steps=20, display_space=display_space)
    sample = history["prediction_sample"]
    assert sample["y_pred"].shape == (len(history["b_hist"]), sample["indices"].size)
    np.testing.assert_allclose(sample["y_pred"][-1], model.predict(X)[sample["indices"]], atol=1e-8)
    np.testing.assert_array_equal(sample["y_true"], y[sample["indices"]])


def test_prediction_sample_is_bounded_and_deterministic():
    X, y = _data(features=3, samples=1000)
    model = LinearRegression().fit(X, y)
    first = ml.fit_history(model, X, y, steps=5)["prediction_sample"]["indices"]
    second = ml.fit_history(model, X, y, steps=5)["prediction_sample"]["indices"]
    assert first.size == PREDICTION_SAMPLE_POINTS
    np.testing.assert_array_equal(first, second)
    assert first[0] == 0 and first[-1] == 999


def test_panels_animate_the_exact_model_states():
    X, y = _data(features=5)
    model = Ridge(alpha=1.0).fit(X, y)
    fig = ml.visualize_lr(model, X, y, show_diagnostics=True, steps=12)
    meta = fig.layout.meta["mlektic_diagnostics"]
    assert meta["panels"] == ["coefficients", "predicted_vs_observed", "residuals"]
    assert meta["coefficient_space"] == "original"
    indices = {uid: next(i for i, t in enumerate(fig.data) if t.uid == uid) for uid in DIAGNOSTIC_UIDS}
    for frame in fig.frames:
        assert set(indices.values()) <= set(frame.traces)
    last = fig.frames[-1]
    bars = _trace(last.data, "DIAG_COEFFICIENTS")
    np.testing.assert_allclose(bars.x, model.coef_, atol=1e-9)
    predictions = _trace(last.data, "DIAG_PREDICTIONS")
    np.testing.assert_allclose(predictions.y, model.predict(X), atol=1e-8)
    np.testing.assert_allclose(predictions.x, y)
    residuals = _trace(last.data, "DIAG_RESIDUALS")
    np.testing.assert_allclose(residuals.y, y - model.predict(X), atol=1e-8)
    names = [shape.name for shape in fig.layout.shapes]
    assert names.count(REFERENCE_SHAPE_NAME) == 2


def test_composition_is_lifted_above_the_band():
    X, y = _data()
    plain = ml.visualize_lr(Ridge().fit(X, y), X, y, show_diagnostics=False)
    fig = ml.visualize_lr(Ridge().fit(X, y), X, y, show_diagnostics=True)
    assert fig.layout.height > plain.layout.height
    band_top = max(fig.layout.yaxis3.domain[1], fig.layout.yaxis4.domain[1], fig.layout.yaxis5.domain[1])
    assert fig.layout.yaxis2.domain[0] > band_top
    equations = [a for a in fig.layout.annotations if str(a.text).startswith("$$")]
    assert equations and all(a.y > band_top for a in equations)


def test_many_features_show_the_largest_fitted_coefficients():
    X, y = make_regression(n_samples=900, n_features=20, n_informative=6, noise=10, random_state=3)
    model = LinearRegression().fit(X, y)
    fig = ml.visualize_lr(model, X, y, show_diagnostics=True)
    meta = fig.layout.meta["mlektic_diagnostics"]
    expected = np.sort(np.argsort(-np.abs(model.coef_))[:DIAGNOSTIC_MAX_BARS])
    assert meta["coefficient_indices"] == expected.tolist()
    assert meta["sampled_points"] == PREDICTION_SAMPLE_POINTS and meta["total_points"] == 900
    titles = " ".join(str(a.text) for a in fig.layout.annotations)
    assert f"{DIAGNOSTIC_MAX_BARS} of 20" in titles
    assert f"{PREDICTION_SAMPLE_POINTS} of 900 points" in titles


def test_transformed_features_report_their_space_and_exact_predictions():
    X, y = _data(features=3)
    model = make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(X, y)
    fig = ml.visualize_lr(model, X, y, show_diagnostics=True)
    assert fig.layout.meta["mlektic_diagnostics"]["coefficient_space"] == "transformed"
    predictions = _trace(fig.frames[-1].data, "DIAG_PREDICTIONS")
    np.testing.assert_allclose(predictions.y, model.predict(X), atol=1e-6)


def test_skins_paint_reference_lines_in_the_text_colour():
    X, y = _data()
    fig = ml.visualize_lr(Ridge().fit(X, y), X, y, show_diagnostics=True, theme="editorial")
    text = get_skin("editorial").palette.text
    references = [shape for shape in fig.layout.shapes if shape.name == REFERENCE_SHAPE_NAME]
    assert references and all(shape.line.color == text for shape in references)


def test_show_diagnostics_is_validated():
    X, y = _data(features=2)
    with pytest.raises(ValueError, match="three or more inputs"):
        ml.visualize_lr(LinearRegression().fit(X, y), X, y, show_diagnostics=True)
    X, y = _data()
    with pytest.raises(TypeError, match="show_diagnostics"):
        ml.visualize_lr(LinearRegression().fit(X, y), X, y, show_diagnostics="yes")
