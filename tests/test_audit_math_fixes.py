"""Regression examples for the December mathematical audit."""

import warnings
from types import SimpleNamespace

import numpy as np
import plotly.graph_objects as go
import pytest
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from mlektic import (
    visualize_gmm,
    visualize_lr_descent,
    visualize_nn_gradient_flow,
    visualize_nn_training_step,
    visualize_regularization,
)
from mlektic.history.engine import HistoryEngine
from mlektic.history.sampling import decimate_history, select_representative_steps
from mlektic.utils.math import _multiclass_cross_entropy, _one_hot
from mlektic.utils.probability import multiclass_probabilities, sigmoid
from mlektic.visualization.linear.descent import normal_equations, simulate_descent
from mlektic.visualization.linear.simple import build_simple_lr_figure
from mlektic.visualization.logistic.prediction import _binary_result_tex
from mlektic.visualization.neural._style import NEURAL_COLORS
from mlektic.visualization.unsupervised.gmm import replay_em
from mlektic.visualization.unsupervised.selection import SCREE_META_KEY, build_pca_reconstruction_figure


def test_a01_equal_dimension_transform():
    X = np.arange(5.0)[:, None]
    model = make_pipeline(FunctionTransformer(lambda x: 2 * x + 3), LinearRegression()).fit(X, 8 * X[:, 0] + 13)
    engine = HistoryEngine(model)
    config = SimpleNamespace(display_space="original")
    data = {"w_hist": np.array([[4.0]]), "coefficient_space": "transformed"}
    U = engine._resolve_eval_X(X, data, config)
    np.testing.assert_allclose(U[:, 0] * 4 + 1, model.predict(X))
    data["coefficient_space"] = "original"
    np.testing.assert_array_equal(engine._resolve_eval_X(X, data, config), X)


@pytest.mark.parametrize(
    "n,budget,expected", [(0, 2, []), (1, 2, [0]), (3, 3, [0, 1, 2]), (4, 1, [0, 3]), (7, 4, [0, 2, 4, 6])]
)
def test_a02_steps(n, budget, expected):
    np.testing.assert_array_equal(select_representative_steps(n, budget), expected)


def test_a02_only_time_axes_are_sampled():
    steps = np.arange(4)
    history = dict(
        loss_hist=steps,
        classes=steps,
        step_indices=steps,
        p_curves_hist=np.eye(4),
        metrics_hist={"Loss": steps},
        state_origins=steps,
        custom=steps,
    )
    result = decimate_history(history, max_frames=2)
    for key in ("classes", "custom"):
        np.testing.assert_array_equal(result[key], steps)
    for values in (result["step_indices"], result["state_origins"], result["metrics_hist"]["Loss"]):
        np.testing.assert_array_equal(values, [0, 3])
    assert result["p_curves_hist"].shape == (2, 4)


def test_a03_negative_tail_and_ovr_normalization():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        np.testing.assert_array_equal(sigmoid([-1000, 0, 1000]), [0, 0.5, 1])
        p = multiclass_probabilities([[-60] * 3, [-1000, -1001, -1002]], "ovr")
    ratios = np.exp(-np.arange(3))
    np.testing.assert_allclose(p[0], np.ones(3) / 3)
    np.testing.assert_allclose(p[1], ratios / ratios.sum())
    q = sigmoid([-1, 2, 3])
    np.testing.assert_allclose(multiclass_probabilities([-1, 2, 3], "ovr"), q / q.sum())


def test_a04_class_order_and_invalid_labels():
    assert _multiclass_cross_entropy([[0.7, 0.2, 0.1]], [20], [20, 10, 30]) == pytest.approx(-np.log(0.7))
    np.testing.assert_array_equal(_one_hot(["b", "a"], ["b", "a"]), np.eye(2))
    with pytest.raises(ValueError):
        _one_hot([15], [10, 20])
    with pytest.raises(ValueError):
        _one_hot([10], [10, 10])


def test_a05_a07_raw_equation_and_intermediate_errors():
    x = np.array([8.0, 10.0, 12.0])
    y = 1.5 * x - 11
    fig = build_simple_lr_figure(
        x,
        y,
        w_hist=[[1.5], [1.5]],
        b_hist=[-12, -10],
        x1_grid=x,
        y_line_hist=[y - 1, y + 1],
        equation_w_hist=[[3], [3]],
        equation_b_hist=[3, 5],
        animation_mode="hybrid",
        interpolation_frames=2,
        show_loss=True,
        loss_hist=[1, 1],
        metrics_hist={"MSE": [1, 1], "MAE": [1, 1], "R²": [5 / 6, 5 / 6]},
    )
    assert isinstance(fig, go.Figure)
    line, loss, equation, metrics = fig.frames[1].data
    np.testing.assert_allclose(line.y, y)
    assert "1.5" in equation.text[0] and "11" in equation.text[0]
    assert loss.y[-1] == pytest.approx(0)
    np.testing.assert_allclose([float(t.split("=")[-1]) for t in metrics.text], [0, 0, 1])


def test_a06_scaled_ridge_trajectory_and_contours():
    x = np.array([1.0, 5.0])
    model = Ridge(alpha=8).fit(x[:, None], x)
    run = simulate_descent(x, x, alpha=8, scale_features=True, steps=5)
    np.testing.assert_allclose(run.optimum, [3, 1])
    for (b, w), loss in zip(run.theta, run.loss):
        assert loss == pytest.approx(np.mean((x - b - run.x * w) ** 2) + 8 * (w / 2) ** 2 / 2)
    fig = visualize_lr_descent(model, x[:, None], x, scale_features=True, steps=5)
    assert fig.layout.meta["mlektic_descent"]["estimator_matches_optimum"]
    contour = next(t for t in fig.data if t.type == "contour")
    b, w = contour.x[0], contour.y[0]
    expected = np.mean((x - b - run.x * w) ** 2) + w**2
    assert contour.customdata[0][0] == pytest.approx(expected)
    assert contour.z[0][0] == pytest.approx(np.sqrt(expected - run.optimum_loss))
    np.testing.assert_allclose(normal_equations(np.ones(2), x, 0), [3, 0])


def test_a08_consistent_binary_decision_compatibility():
    # Counterfactual labels require a separate change in logistic/prediction.py.
    assert r"\hat{p}_k=1" in _binary_result_tex(0.9, 20, np.array([10, 20]), 3)


@pytest.mark.parametrize("family", [Ridge, Lasso])
@pytest.mark.parametrize("alpha", [0.0, 0.3])
@pytest.mark.parametrize("intercept", [True, False])
def test_f01_a09_regularization_objective(family, alpha, intercept):
    X = np.array([[1.0, 2.0], [2.0, 5.0], [3.0, 1.0], [4.0, 4.0]])
    y = np.array([4.0, 2.0, 6.0, 8.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # sklearn discourages fitting Lasso at zero.
        model = family(alpha=alpha, fit_intercept=intercept).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fig = visualize_regularization(model, X, y, frames=4)
    assert isinstance(fig, go.Figure)
    meta = fig.layout.meta["mlektic_regularization"]
    assert meta["alphas"][-1] == alpha
    assert fig.layout.xaxis2.type == ("log" if alpha else "linear")
    np.testing.assert_allclose(meta["coefficients"][-1], model.coef_)
    np.testing.assert_allclose(meta["least_squares"], LinearRegression(fit_intercept=intercept).fit(X, y).coef_)
    assert meta["rss"][-1] == pytest.approx(np.sum((y - model.predict(X)) ** 2))


@pytest.mark.parametrize("constant", [True, False])
def test_a10_singular_contours(constant):
    x = np.ones(6) if constant else np.arange(6.0)
    X, y = np.column_stack([x, x]), 3 * x + 1
    fig = visualize_regularization(Ridge(alpha=3).fit(X, y), X, y, frames=4)
    trace = next(t for t in fig.frames[-1].data if t.uid == "REG_TOUCHING")
    points = np.column_stack([trace.x, trace.y])
    if constant:
        assert not points.size
    else:
        points = points[np.isfinite(points).all(axis=1)]
        assert points.shape == (4, 2)
        residual = (y - y.mean())[:, None] - (X - X.mean(0)) @ points.T
        np.testing.assert_allclose(np.sum(residual**2, axis=0), fig.layout.meta["mlektic_regularization"]["rss"][-1])


@pytest.mark.parametrize(
    "kind,formula", [("full", "Sigma_k=C_k"), ("diag", "Diag"), ("spherical", "operatorname{tr}"), ("tied", "N_k C_k")]
)
def test_a11_em_equations_and_replay(kind, formula):
    X = np.random.default_rng(3).normal(size=(50, 2))
    model = GaussianMixture(1, covariance_type=kind, reg_covar=0.02, init_params="random", random_state=2).fit(X)
    fig = visualize_gmm(model, X)
    texts = " ".join(a.text for a in fig.frames[-1].layout.annotations)
    assert r"\ell=" in texts
    assert formula in texts and "0.02" in texts
    state = replay_em(model, X)[0][-1]
    np.testing.assert_allclose(state.responsibilities, model.predict_proba(X))
    assert state.log_likelihood == pytest.approx(model.score(X))
    cov = np.cov(X.T, bias=True)
    if kind == "diag":
        cov = np.diag(cov.diagonal())
    if kind == "spherical":
        cov = np.eye(2) * np.trace(cov) / 2
    np.testing.assert_allclose(state.covariances[0], cov + 0.02 * np.eye(2))


def test_a12_truncated_spectrum():
    X = np.random.default_rng(8).normal(size=(30, 4))
    model = PCA(2).fit(X)
    fig = build_pca_reconstruction_figure(model, X, ks=[1, 2], rows=[0, 1], image_shape=None, title="PCA")
    meta = fig.layout.meta[SCREE_META_KEY]
    assert meta["variance_left_out"][-1] > 0
    np.testing.assert_allclose(meta["variance_left_out"], meta["reconstruction_mse"])


def test_f02_single_string_and_mismatch():
    history = {"steps": [0, 1], "gradient_norms": {"0.weight": [0.2, 0.1]}, "loss": [2, 1]}
    for labels in ("mlp", ["mlp"]):
        fig = visualize_nn_gradient_flow(history, labels=labels)
        assert fig.layout.meta["mlektic_neural_gradient_flow"]["runs"] == ["mlp"]
    with pytest.raises(ValueError, match="every history"):
        visualize_nn_gradient_flow({"a": history, "b": history}, labels="ab")


@pytest.mark.parametrize("activation", ["Softmax", "LogSoftmax", "Tanh"])
def test_b04_b05_f05_backward_pulses_jacobian_and_batch(activation):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    act = nn.Tanh() if activation == "Tanh" else getattr(nn, activation)(dim=1)
    model = nn.Sequential(nn.Linear(2, 2), act, nn.Linear(2, 1))
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.fill_(0.5)
        model[2].weight.copy_(torch.tensor([[-2.0, 1.0]]))
        model[2].bias.zero_()
    X, y = torch.arange(8.0).reshape(4, 2), torch.tensor([-3.0, 2.0, 4.0, 5.0])
    figures = [visualize_nn_training_step(model, a, b, nn.MSELoss()) for a, b in [(X, y), (X[:1], y[:1]), (X[0], y[0])]]
    for fig in figures:
        assert isinstance(fig, go.Figure)
        meta = fig.layout.meta["mlektic_neural_training_step"]
        assert meta["loss_before"] == pytest.approx(float((model(X[:1]).item() + 3) ** 2))
    frames = {f.name: f for f in figures[0].frames}
    assert "row 0" in frames["start"].data[-1].text[0]
    frame = frames["backward_2_out"]
    pulses = next(t for i, t in zip(frame.traces, frame.data) if figures[0].data[i].uid == "NN_STEP_PULSES")
    assert list(pulses.marker.color[:2]) == [NEURAL_COLORS["update_negative"], NEURAL_COLORS["update_positive"]]
    np.testing.assert_allclose(pulses.marker.size[:2], [20, 13])
    rule = frames["backward_1_node"].data[-1].text[0]
    assert ("⊙" in rule) == (activation == "Tanh")
    assert ("J<sub>" in rule) == (activation != "Tanh")
