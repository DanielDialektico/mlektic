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


# --- A6/A7: neural decision and representation text stays inside its panel ---


def test_wrap_html_breaks_by_visible_width_without_splitting_tags():
    from mlektic.visualization.neural.geometry import wrap_html

    text = '<span style="color:#abc">alpha beta</span> gamma delta epsilon<br>short'
    wrapped = wrap_html(text, 16)
    lines = wrapped.split("<br>")
    assert lines[-1] == "short"
    assert '<span style="color:#abc">' in wrapped
    import re

    for line in lines:
        assert len(re.sub(r"<[^>]*>", "", line)) <= 16
    assert wrap_html("no wrapping needed", 40) == "no wrapping needed"


def _xor_history():
    torch = pytest.importorskip("torch")
    from mlektic import TorchTrainingRecorder

    torch.manual_seed(11)
    rng = np.random.default_rng(3)
    centers = np.array([[-1, -1], [1, 1], [-1, 1], [1, -1]], dtype=np.float32)
    index = rng.integers(0, 4, 80)
    X = torch.tensor((centers[index] + rng.normal(0, 0.35, (80, 2))).astype(np.float32))
    y = torch.tensor(np.array([0, 0, 1, 1])[index].astype(np.float32)[:, None])
    model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1), torch.nn.Sigmoid())
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    recorder = TorchTrainingRecorder(model, optimizer=optimizer, loss_fn=criterion)
    for step in range(20):
        optimizer.zero_grad()
        prediction = model(X)
        loss = criterion(prediction, y)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 5 == 0:
            recorder.record(
                step + 1, loss=loss.detach(), predictions=prediction.detach(), targets=y, task="classification"
            )
    recorder.close()
    return model, X, y, recorder.to_history()


def test_decision_field_colorbar_sits_between_the_two_columns():
    from mlektic import visualize_nn_decision

    model, X, y, history = _xor_history()
    figure = visualize_nn_decision(model, X, history, targets=y, features=(0, 1))
    left_end = figure.layout.xaxis.domain[1]
    right_start = figure.layout.xaxis2.domain[0]
    bars = [
        trace.colorbar.x
        for trace in figure.data
        if getattr(trace, "showscale", False) and getattr(trace, "xaxis", None) in (None, "x")
    ]
    assert bars, "the decision field keeps its colorbar"
    assert all(left_end < x < right_start for x in bars)


def test_neural_explanations_wrap_instead_of_overflowing():
    import re

    from mlektic import visualize_nn_decision, visualize_nn_representation

    model, X, y, history = _xor_history()
    figures = [
        visualize_nn_decision(model, X, history, targets=y, features=(0, 1)),
        visualize_nn_representation(model, X, history, targets=y),
    ]
    for figure in figures:
        texts = [str(item.text) for item in figure.layout.annotations or ()]
        for menu in figure.layout.updatemenus or ():
            for button in menu.buttons:
                for arg in button.args or ():
                    if isinstance(arg, dict):
                        texts.extend(str(value) for key, value in arg.items() if "annotations" in key and "text" in key)
        for text in texts:
            if "$" in text:
                continue
            for line in text.split("<br>"):
                assert len(re.sub(r"<[^>]*>", "", line)) <= 112, line


# --- A9: the logistic substitution evaluates z before applying σ ---


@pytest.mark.parametrize("d", [1, 2])
def test_logistic_substitution_shows_z_before_sigma(d):
    from sklearn.linear_model import LogisticRegression

    from mlektic import explain_logistic_prediction

    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, d))
    y = (X[:, 0] > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    query = np.full((1, d), 0.3)
    figure = explain_logistic_prediction(model, X, y, x_query=query)
    p_hat = model.predict_proba(query)[0, 1]
    z_hat = float(model.decision_function(query)[0])

    texts = _all_texts(figure)
    substitution = [text for text in texts if r"\sigma(z)" in text and "e^{-(" in text]
    assert substitution, "the substitution writes σ(z) = 1/(1+e^{-(z)})"
    assert any(f"{p_hat:.4f}" in text for text in substitution)
    assert any(f"{abs(z_hat):.4f}" in text for text in substitution)


def _all_texts(figure):
    texts = [str(item.text) for item in figure.layout.annotations or ()]
    for frame in figure.frames or ():
        texts.extend(str(item.text) for item in frame.layout.annotations or ())
    for menu in figure.layout.updatemenus or ():
        for button in menu.buttons:
            for arg in button.args or ():
                if isinstance(arg, dict):
                    for value in arg.values():
                        if isinstance(value, (list, tuple)):
                            texts.extend(str(item.get("text", "")) for item in value if isinstance(item, dict))
                        elif isinstance(value, str):
                            texts.append(value)
    traces = list(figure.data)
    for frame in figure.frames or ():
        traces.extend(frame.data or ())
    for trace in traces:
        text = getattr(trace, "text", None)
        if isinstance(text, str):
            texts.append(text)
        elif isinstance(text, (list, tuple)):
            texts.extend(item for item in text if isinstance(item, str))
    return texts


# --- A11: a constant polynomial feature joins the intercept ---


def _quadratic():
    rng = np.random.default_rng(0)
    X = np.linspace(-3, 3, 60).reshape(-1, 1)
    y = 0.5 * X[:, 0] ** 2 - X[:, 0] + rng.normal(0, 0.3, 60)
    return X, y


def test_polynomial_equations_show_a_single_intercept():
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    from mlektic import explain_logistic_prediction, explain_lr_prediction, visualize_logistic, visualize_lr

    X, y = _quadratic()
    labels = (X[:, 0] > 0).astype(int)
    linear = make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(X, y)
    logistic = make_pipeline(PolynomialFeatures(2), LogisticRegression()).fit(X, labels)
    figures = [
        visualize_lr(linear, X, y, steps=4),
        explain_lr_prediction(linear, X, y, x_query=[[1.0]]),
        visualize_logistic(logistic, X, labels, steps=4),
        explain_logistic_prediction(logistic, X, labels, x_query=[[0.5]]),
    ]
    for figure in figures:
        joined = " ".join(_all_texts(figure))
        assert r"\mathrm{1}" not in joined
        assert r"\theta_{3}" not in joined
    assert "1 variable → 2 features" in figures[0].layout.title.text
    assert "d=1 → 2 features" in figures[2].layout.title.text


def test_folding_the_constant_feature_keeps_every_score_exact():
    from mlektic.visualization.feature_terms import fold_constant_features, fold_constant_terms

    weights = np.array([[0.5, 2.0, -1.0], [0.25, 1.0, 3.0]])
    history = {"w_hist": weights, "b_hist": np.array([1.0, -2.0]), "loss_hist": np.zeros(2)}
    folded, names, _ = fold_constant_features(history, ["1", "x_1", "x_1^2"])
    assert names == ["x_1", "x_1^2"]
    np.testing.assert_allclose(folded["b_hist"], [1.5, -1.75])
    np.testing.assert_allclose(folded["w_hist"], weights[:, 1:])
    assert history["w_hist"].shape == (2, 3), "the supplied history is not modified"

    u = np.array([1.0, 0.7, 0.49])
    names, W, b, values = fold_constant_terms(["1", "x_1", "x_1^2"], np.array([[0.5, 2.0, -1.0]]), np.array([1.0]), u)
    assert names == ["x_1", "x_1^2"]
    np.testing.assert_allclose(W @ values + b, np.array([[0.5, 2.0, -1.0]]) @ u + 1.0)


# --- A12: numeric equations follow the symbolic order and sign convention ---


def test_simple_linear_numeric_equation_follows_the_symbolic_order():
    from sklearn.linear_model import SGDRegressor as Regressor

    from mlektic import visualize_lr

    X, y = _line_data()
    model = Regressor(max_iter=50, random_state=0).fit(X, y)
    figure = visualize_lr(model, X, y, steps=4)
    numeric = [text for text in _all_texts(figure) if text.startswith(r"$\hat{y}=(")]
    assert numeric
    for text in numeric:
        assert text.rstrip("$").endswith("x_1")
    # θ0 first, then θ1·x1, exactly as in the symbolic line above it.
    final = numeric[-1]
    assert final.index(f"{model.intercept_[0]:.4f}") < final.index(f"{model.coef_[0]:.4f}")


def test_multiclass_equations_use_parentheses_without_explicit_plus_or_negative_zero():
    from sklearn.linear_model import LogisticRegression

    from mlektic import visualize_logistic

    X, y = load_iris(return_X_y=True)
    for columns in ([2], [2, 3]):
        figure = visualize_logistic(LogisticRegression(max_iter=500).fit(X[:, columns], y), X[:, columns], y, steps=4)
        joined = " ".join(_all_texts(figure))
        assert "(+" not in joined
        assert "-0.0000" not in joined and "−0.0000" not in joined


def test_coefficient_text_never_writes_negative_zero():
    from mlektic.visualization.feature_terms import coefficient_text

    assert coefficient_text(-0.00001, 4) == "0.0000"
    assert coefficient_text(1.5, 2) == "1.50"
    assert coefficient_text(-1.5, 2) == "-1.50"


# --- A8: four-feature multiclass equations stay inside the canvas ---


def test_multiclass_nd_scores_row_is_short_enough_for_the_canvas():
    from sklearn.linear_model import LogisticRegression

    from mlektic import visualize_logistic

    X, y = load_iris(return_X_y=True)
    figure = visualize_logistic(LogisticRegression(max_iter=500).fit(X, y), X, y, steps=4, show_loss=False)
    for items in [figure.layout.annotations, *(frame.layout.annotations for frame in figure.frames)]:
        scores = str(items[4].text)
        # Two visible features per score, then the omission mark and the last feature.
        assert scores.count(r"x_{2}") == 2
        assert r"x_{3}" not in scores
        assert scores.count(r"x_{4}") == 2
        assert float(items[5].y) == pytest.approx(0.255)
