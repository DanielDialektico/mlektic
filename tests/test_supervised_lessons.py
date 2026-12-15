"""Regularization paths, bias and variance, and decision thresholds."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.svm import LinearSVC

from mlektic import (
    visualize_bias_variance,
    visualize_boosting,
    visualize_knn,
    visualize_regularization,
    visualize_svm,
    visualize_threshold,
    visualize_tree,
)
from mlektic.visualization.supervised.regularization import Penalty
from mlektic.visualization.supervised.threshold import rates


@pytest.fixture
def two_inputs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2)) @ np.array([[1, 0.6], [0, 0.8]])
    return X, 3 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0, 1, 80)


@pytest.mark.parametrize("estimator", [Ridge(alpha=20.0), Lasso(alpha=0.3), ElasticNet(alpha=0.3, l1_ratio=0.5)])
def test_the_path_ends_at_the_estimators_fit(estimator, two_inputs):
    X, y = two_inputs
    model = estimator.fit(X, y)
    figure = visualize_regularization(model, X, y, frames=12)
    meta = figure.layout.meta["mlektic_regularization"]
    assert meta["final_matches_estimator"] is True
    assert meta["alphas"][-1] == pytest.approx(model.alpha)
    assert np.all(np.diff(meta["alphas"]) < 0)
    assert meta["geometry"].startswith("constraint region")
    np.testing.assert_allclose(meta["least_squares"], LinearRegression().fit(X, y).coef_)


def test_lasso_starts_with_every_coefficient_at_zero_and_releases_them(two_inputs):
    X, y = two_inputs
    meta = visualize_regularization(Lasso(alpha=0.3).fit(X, y), X, y, frames=30).layout.meta["mlektic_regularization"]
    assert meta["zero_counts"][0] == 2
    assert meta["zero_counts"][-1] < 2
    assert all(a >= b for a, b in zip(meta["zero_counts"], meta["zero_counts"][1:]))


def test_the_moving_region_passes_through_the_current_coefficients(two_inputs):
    X, y = two_inputs
    figure = visualize_regularization(Lasso(alpha=0.3).fit(X, y), X, y, frames=10)
    frame = figure.frames[6]
    region = next(trace for trace in frame.data if trace.uid == "REG_REGION")
    point = next(trace for trace in frame.data if trace.uid == "MODEL_POINT")
    l1 = abs(point.x[0]) + abs(point.y[0])
    assert np.max(np.abs(np.abs(region.x) + np.abs(region.y))) == pytest.approx(l1, rel=1e-6)


def test_elastic_net_boundary_has_the_requested_penalty():
    penalty = Penalty("ElasticNet", 1.0, 0.4, 1.0)
    for point in penalty.boundary(0.7, points=13):
        assert penalty.value(point) == pytest.approx(0.7)


def test_wider_inputs_draw_coefficient_bars():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 5))
    y = X @ np.array([3, -2, 0, 0, 1]) + rng.normal(0, 1, 100)
    figure = visualize_regularization(Lasso(alpha=0.05).fit(X, y), X, y, frames=8)
    assert figure.layout.meta["mlektic_regularization"]["geometry"] == "coefficient bars"
    assert any(trace.type == "bar" for trace in figure.frames[0].data)


def test_bias_variance_records_both_errors_and_the_best_degree():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(-3, 3, 60))
    y = np.sin(x) + 0.3 * rng.normal(size=60)
    figure = visualize_bias_variance(x, y, degrees=range(1, 11))
    meta = figure.layout.meta["mlektic_bias_variance"]
    assert meta["degrees"] == list(range(1, 11))
    assert meta["training_mse"][-1] < meta["training_mse"][0]
    assert meta["best_degree"] == meta["degrees"][int(np.argmin(meta["validation_mse"]))]
    assert meta["train_rows"] + meta["validation_rows"] == 60
    with pytest.raises(ValueError, match="one column"):
        visualize_bias_variance(np.column_stack([x, x]), y)
    with pytest.raises(ValueError, match="degrees"):
        visualize_bias_variance(x, y, degrees=[0, 1])


@pytest.fixture
def binary():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] + 0.6 * X[:, 1] + rng.normal(0, 0.8, 200) > 0).astype(int)
    return X, y


def test_threshold_sweep_traces_roc_from_corner_to_corner(binary):
    X, y = binary
    model = LogisticRegression().fit(X, y)
    meta = visualize_threshold(model, X, y, frames=20).layout.meta["mlektic_threshold"]
    first, last = meta["states"][0], meta["states"][-1]
    assert (first["tpr"], first["fpr"]) == (0.0, 0.0)
    assert (last["tpr"], last["fpr"]) == (1.0, 1.0)
    assert meta["estimator_threshold"] == 0.5
    expected = model.predict(X) == 1
    assert meta["at_estimator_threshold"]["tp"] == int(np.sum(expected & (y == 1)))
    from sklearn.metrics import roc_auc_score

    assert meta["auc"] == pytest.approx(roc_auc_score(y, model.predict_proba(X)[:, 1]))


def test_threshold_uses_the_decision_function_without_probabilities(binary):
    X, y = binary
    meta = visualize_threshold(LinearSVC().fit(X, y), X, y, frames=5).layout.meta["mlektic_threshold"]
    assert meta["estimator_threshold"] == 0.0
    assert meta["score"].startswith("decision value")


def test_rates_count_every_row():
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    counts = rates(scores, np.array([False, True, False, True]), 0.5)
    assert (counts["tp"], counts["fp"], counts["fn"], counts["tn"]) == (1, 1, 1, 1)


@pytest.fixture
def three_blobs():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.9, (50, 2)) for c in [(0, 0), (3, 1), (1.5, 3)]])
    return X, np.repeat([0, 1, 2], 50)


def test_tree_depths_lower_the_leaf_impurity_and_end_at_the_fitted_tree(three_blobs):
    from sklearn.tree import DecisionTreeClassifier

    X, y = three_blobs
    model = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    figure = visualize_tree(model, X, y)
    meta = figure.layout.meta["mlektic_tree"]
    assert meta["depths"] == [0, 1, 2, 3]
    assert np.all(np.diff(meta["leaf_impurity"]) <= 1e-12)
    assert meta["training_accuracy"][-1] == pytest.approx(model.score(X, y))
    assert meta["training_accuracy"][0] == pytest.approx(np.max(np.bincount(y)) / len(y))


def test_regression_tree_steps_match_the_fitted_tree():
    from sklearn.tree import DecisionTreeRegressor

    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(-3, 3, 60)).reshape(-1, 1)
    y = np.sin(x[:, 0]) + 0.2 * rng.normal(size=60)
    model = DecisionTreeRegressor(max_depth=3).fit(x, y)
    meta = visualize_tree(model, x, y).layout.meta["mlektic_tree"]
    assert meta["training_MSE"][-1] == pytest.approx(np.mean((model.predict(x) - y) ** 2))


def test_boosting_frames_are_the_staged_predictions(three_blobs):
    from sklearn.ensemble import AdaBoostClassifier, GradientBoostingRegressor

    X, y = three_blobs
    model = AdaBoostClassifier(n_estimators=30, random_state=0).fit(X, y)
    meta = visualize_boosting(model, X, y, max_frames=10).layout.meta["mlektic_boosting"]
    assert meta["stages"] == 30 and meta["displayed_stages"][-1] == 30
    assert meta["training_error_rate"][-1] == pytest.approx(1 - model.score(X, y))
    rng = np.random.default_rng(2)
    x = rng.uniform(-3, 3, (60, 1))
    t = np.sin(x[:, 0])
    regressor = GradientBoostingRegressor(n_estimators=40, max_depth=2).fit(x, t)
    figure = visualize_boosting(regressor, x, t, max_frames=12)
    meta = figure.layout.meta["mlektic_boosting"]
    assert meta["training_MSE"][-1] == pytest.approx(np.mean((regressor.predict(x) - t) ** 2))
    assert np.all(np.diff(meta["training_MSE"]) <= 1e-12)


def test_knn_training_accuracy_is_perfect_at_k_one(three_blobs):
    from sklearn.neighbors import KNeighborsClassifier

    X, y = three_blobs
    meta = visualize_knn(KNeighborsClassifier(5).fit(X, y), X, y, ks=[1, 3, 5, 9]).layout.meta["mlektic_knn"]
    assert meta["training_accuracy"][0] == 1.0
    assert meta["best_k"] in [1, 3, 5, 9] and meta["estimator_k"] == 5
    with pytest.raises(ValueError, match="ks"):
        visualize_knn(KNeighborsClassifier(5).fit(X, y), X, y, ks=[0])


def test_svm_margin_narrows_as_c_rises_and_ends_at_the_estimator(three_blobs):
    from sklearn.svm import SVC

    X, y = three_blobs
    binary = (y > 0).astype(int)
    model = SVC(kernel="linear", C=1.0).fit(X, binary)
    meta = visualize_svm(model, X, binary, frames=6).layout.meta["mlektic_svm"]
    assert meta["Cs"][-1] == pytest.approx(1.0)
    assert meta["final_matches_estimator"] is True
    assert meta["margin_width"][0] > meta["margin_width"][-1]
    assert meta["support_vectors"][0] >= meta["support_vectors"][-1]
    with pytest.raises(ValueError, match="binary"):
        visualize_svm(SVC().fit(X, y), X, y)


def test_calibration_bins_are_scikit_learns(two_inputs):
    from sklearn.calibration import calibration_curve

    from mlektic import visualize_calibration

    X, y = two_inputs
    labels = (y > 0).astype(int)
    model = LogisticRegression().fit(X, labels)
    probabilities = model.predict_proba(X)[:, 1]
    for strategy in ("uniform", "quantile"):
        meta = visualize_calibration(model, X, labels, n_bins=8, strategy=strategy).layout.meta["mlektic_calibration"]
        observed, predicted = calibration_curve(labels, probabilities, n_bins=8, strategy=strategy)
        np.testing.assert_allclose(meta["fraction_positive"], observed)
        np.testing.assert_allclose(meta["mean_predicted"], predicted)
        assert sum(meta["counts"]) == len(X)
        gaps = np.abs(np.asarray(meta["mean_predicted"]) - meta["fraction_positive"])
        assert meta["ece"] == pytest.approx(float(np.sum(np.asarray(meta["counts"]) / len(X) * gaps)))
    with pytest.raises(ValueError, match="strategy"):
        visualize_calibration(model, X, labels, strategy="kmeans")


@pytest.mark.parametrize("kind", ["LDA", "QDA", "NB"])
def test_gaussian_classifier_ends_on_the_estimators_fit(kind):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.naive_bayes import GaussianNB

    from mlektic import visualize_gaussian_classifier

    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(c, 0.8, (40, 2)) for c in [(0, 0), (3, 1), (1, 3)]])
    y = np.repeat([0, 1, 2], 40)
    model = {"LDA": LinearDiscriminantAnalysis(), "QDA": QuadraticDiscriminantAnalysis(), "NB": GaussianNB()}[kind]
    model.fit(X, y)
    figure = visualize_gaussian_classifier(model, X, y, frames=8)
    meta = figure.layout.meta["mlektic_gaussian_classifier"]
    assert meta["final_matches_estimator"] is True
    assert meta["sizes"][-1] == len(X) and meta["sizes"][0] == 9
    assert meta["accuracy_all"][-1] == pytest.approx(model.score(X, y))
    with pytest.raises(TypeError, match="LinearDiscriminantAnalysis"):
        visualize_gaussian_classifier(LogisticRegression().fit(X, y), X, y)


def test_perceptron_replay_uses_scikit_learns_updates():
    from sklearn.linear_model import Perceptron

    from mlektic import visualize_perceptron
    from mlektic.visualization.supervised.perceptron import replay_perceptron

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = (X[:, 0] - X[:, 1] > 0).astype(int)
    X[y == 1] += [0.2, -0.2]
    run = replay_perceptron(Perceptron(), X, y, epochs=50, random_state=0)
    assert run["converged"] and run["updates_per_epoch"][-1] == 0
    assert run["updates"][-1]["mistakes"] == 0
    # Every update is w ← w + η yᵢ xᵢ for the point that triggered it.
    for before, after in zip(run["updates"], run["updates"][1:]):
        sign = 1.0 if y[after["point"]] == 1 else -1.0
        np.testing.assert_allclose(after["w"] - before["w"], sign * X[after["point"]])
    np.testing.assert_allclose(run["model"].coef_[0], run["updates"][-1]["w"])
    meta = visualize_perceptron(Perceptron(), X, y, max_frames=5).layout.meta["mlektic_perceptron"]
    assert len(meta["frames"]) == 5 and meta["frames"][0] == 0 and meta["frames"][-1] == meta["updates"]


def test_svm_lift_heights_are_the_decision_function():
    from sklearn.datasets import make_circles
    from sklearn.svm import SVC

    from mlektic import visualize_svm_lift

    X, y = make_circles(80, noise=0.1, factor=0.4, random_state=0)
    model = SVC(kernel="rbf", C=3).fit(X, y)
    figure = visualize_svm_lift(model, X, y, lift_frames=4, turn_frames=2)
    meta = figure.layout.meta["mlektic_svm_lift"]
    np.testing.assert_allclose(meta["heights"], model.decision_function(X))
    assert meta["support_vectors"] == len(model.support_)
    assert len(figure.frames) == 6
    assert figure.frames[-1].layout.scene.camera.eye.z < figure.frames[0].layout.scene.camera.eye.z
    with pytest.raises(TypeError, match="SVC"):
        visualize_svm_lift(LinearSVC().fit(X, y), X, y)
