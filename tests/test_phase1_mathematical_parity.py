import numpy as np
import plotly.graph_objects as go
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression, SGDClassifier, SGDRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from mlektic import visualize_logistic, visualize_lr
from mlektic.mathematics import attach_math_contract, threshold_label
from mlektic.services.linear_history import fit_history_logistic
from mlektic.utils.math import _sigmoid
from mlektic.utils.probability import multiclass_probabilities


def _linear_data(dimensions=3):
    rng = np.random.default_rng(101 + dimensions)
    X = rng.normal(size=(90, dimensions))
    coefficients = np.linspace(0.5, 1.5, dimensions)
    y = 0.75 + X @ coefficients + rng.normal(scale=0.03, size=X.shape[0])
    return X, y


def _binary_data(dimensions=2, *, string_labels=False):
    rng = np.random.default_rng(211 + dimensions)
    X = rng.normal(size=(100, dimensions))
    score = 0.4 + X[:, 0] - 0.65 * X[:, min(1, dimensions - 1)]
    binary = (score > 0).astype(int)
    y = np.where(binary, "admitted", "not_admitted") if string_labels else binary
    return X, y


def _multiclass_data(dimensions=2):
    rng = np.random.default_rng(307 + dimensions)
    X = rng.normal(size=(120, dimensions))
    second = X[:, 1] if dimensions > 1 else -X[:, 0]
    scores = np.column_stack([X[:, 0], second, -X[:, 0] - second])
    y = np.array(["blue", "green", "red"])[np.argmax(scores, axis=1)]
    y[:3] = np.array(["blue", "green", "red"])
    return X, y


@pytest.mark.parametrize("detail", ["academic", "complete"])
@pytest.mark.parametrize(
    "family", ["linear_regression", "binary_logistic_regression", "multiclass_logistic_regression"]
)
def test_fitted_model_heading_has_extra_gap_without_changing_later_row_spacing(detail, family):
    figure = go.Figure(layout=dict(height=600, margin=dict(t=110, b=70)))
    figure.frames = [go.Frame(name="0", layout=dict(annotations=[]))]
    contract = {
        "detail": detail,
        "family": family,
        "panel": [
            "<b>Fitted-model derivation</b>",
            {"text": r"$z=\underbrace{\mathbf{x}^\top\boldsymbol{\theta}}_{\text{contributions}}$", "visual_lines": 4},
            "$z=1$",
        ],
    }
    attach_math_contract(figure, contract)
    heading, expansion, following = figure.layout.annotations
    plot_height = 600 - 110 - 70
    # Heading 32 px; expansion 52 + 3*24 px; normal gap 10 px;
    # only the heading-to-equation gap receives another 12 px.
    assert (heading.y - expansion.y) * plot_height == pytest.approx(100)
    assert (expansion.y - following.y) * plot_height == pytest.approx(88)
    if family == "multiclass_logistic_regression":
        assert [item.y for item in figure.frames[0].layout.annotations] == [
            item.y for item in figure.layout.annotations
        ]


def test_linear_academic_contract_reconstructs_prediction_and_metrics():
    X, y = _linear_data(3)
    model = LinearRegression().fit(X, y)

    figure = visualize_lr(
        model,
        X,
        y,
        steps=7,
        detail="complete",
        feature_names=["length", "width", "density"],
        sample_index=5,
    )

    contract = figure.layout.meta["mlektic_math"]
    sample = contract["sample"]
    assert contract["detail"] == "complete"
    assert contract["feature_names"] == ["length", "width", "density"]
    assert sample["matches_model"] is True
    np.testing.assert_allclose(
        sample["contribution_sum"] + contract["parameters"]["intercept"],
        model.predict(X[[5]])[0],
    )
    np.testing.assert_allclose(contract["objective"]["value"], np.mean((y - model.predict(X)) ** 2))
    assert contract["objective"]["role"] == "empirical evaluation metric"
    assert contract["update_rule"]["shown_as_exact_estimator_rule"] is False
    assert figure.layout.height > 600
    assert any("Fitted-model derivation" in annotation.text for annotation in figure.layout.annotations)


def test_standard_scaler_original_space_conversion_preserves_linear_prediction():
    X, y = _linear_data(4)
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)

    figure = visualize_lr(model, X, y, steps=4, detail="academic", sample_index=11)
    contract = figure.layout.meta["mlektic_math"]

    assert contract["equation_space"] == "original"
    assert contract["feature_space"]["is_affine"] is True
    assert contract["feature_space"]["raw_space_coefficients_available"] is True
    assert contract["sample"]["matches_model"] is True
    np.testing.assert_allclose(
        contract["sample"]["reconstructed_prediction"],
        model.predict(X[[11]])[0],
        rtol=1e-10,
        atol=1e-12,
    )


def test_non_affine_pipeline_uses_transformed_feature_mathematics_honestly():
    X = np.linspace(-2.0, 2.0, 70).reshape(-1, 1)
    y = 1.0 - 0.5 * X[:, 0] + 2.0 * X[:, 0] ** 2
    model = make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()).fit(X, y)

    figure = visualize_lr(model, X, y, steps=5, detail="complete", sample_index=9, theme="classic")
    contract = figure.layout.meta["mlektic_math"]

    assert contract["equation_space"] == "transformed"
    assert contract["feature_space"]["is_affine"] is False
    assert contract["feature_space"]["raw_space_coefficients_available"] is False
    assert contract["feature_names"] == ["x_1", "x_1^2"]
    assert contract["symbolic_feature_names"] == ["x_1", "x_1^2"]
    assert contract["sample"]["matches_model"] is True
    assert "Raw-space coefficients are not claimed" in contract["feature_space"]["statement"]

    symbolic = next(
        annotation.text
        for annotation in figure.layout.annotations
        if annotation.text.startswith(r"$\hat{y}=\theta_0")
    )
    final_equation = next(
        trace.text[0]
        for trace in figure.frames[-1].data
        if trace.uid == "NUMERIC_EQUATION"
    )
    fitted_coefficients = model.named_steps["linearregression"].coef_
    assert r"\theta_{1}x_{1}" in symbolic
    assert r"\theta_{2}x_{1}^{2}" in symbolic
    assert r"x_{1}^{2}" in final_equation
    assert "f_t" not in final_equation
    assert f"({fitted_coefficients[1]:.4f})" in final_equation


def test_polynomial_equations_use_canonical_x_symbols_not_long_axis_names():
    X = np.linspace(-2.0, 2.0, 70).reshape(-1, 1)
    y = 1.0 - 0.5 * X[:, 0] + 2.0 * X[:, 0] ** 2 - 0.3 * X[:, 0] ** 3
    model = make_pipeline(PolynomialFeatures(3, include_bias=False), LinearRegression()).fit(X, y)
    descriptive_name = "Body mass index standardized with a deliberately long label"

    figure = visualize_lr(
        model,
        X,
        y,
        steps=5,
        detail="complete",
        feature_names=[descriptive_name],
    )
    contract = figure.layout.meta["mlektic_math"]
    symbolic = next(
        annotation.text
        for annotation in figure.layout.annotations
        if annotation.text.startswith(r"$\hat{y}=\theta_0")
    )
    final_equation = next(
        trace.text[0]
        for trace in figure.frames[-1].data
        if trace.uid == "NUMERIC_EQUATION"
    )
    lower_math = " ".join(
        str(annotation.text)
        for annotation in figure.layout.annotations
        if float(annotation.y or 0) < 0
    )

    assert figure.layout.xaxis.title.text == descriptive_name
    assert contract["feature_space"]["input_feature_names"] == [descriptive_name]
    assert contract["feature_names"] == [
        descriptive_name,
        f"{descriptive_name}^2",
        f"{descriptive_name}^3",
    ]
    assert contract["symbolic_feature_names"] == ["x_1", "x_1^2", "x_1^3"]
    assert r"\theta_{1}x_{1}" in symbolic
    assert r"\theta_{2}x_{1}^{2}" in symbolic
    assert r"\theta_{3}x_{1}^{3}" in symbolic
    assert descriptive_name not in symbolic
    assert descriptive_name not in final_equation
    assert descriptive_name not in lower_math
    assert r"x_{1}^{3}" in final_equation
    assert r"_{x_{1}^{3}}" in lower_math


def test_non_affine_logistic_pipeline_reconstructs_transformed_probability():
    X = np.linspace(-3.0, 3.0, 100).reshape(-1, 1)
    y = ((X[:, 0] < -1.0) | (X[:, 0] > 1.0)).astype(int)
    model = make_pipeline(
        PolynomialFeatures(2, include_bias=False),
        LogisticRegression(max_iter=1000),
    ).fit(X, y)

    figure = visualize_logistic(model, X, y, steps=5, detail="academic", sample_index=12)
    contract = figure.layout.meta["mlektic_math"]

    assert contract["equation_space"] == "transformed"
    assert contract["feature_names"] == ["x_1", "x_1^2"]
    assert contract["sample"]["matches_model"] is True
    np.testing.assert_allclose(
        contract["sample"]["model_probabilities"],
        model.predict_proba(X[[12]])[0],
        atol=1e-10,
    )


def test_binary_contract_uses_fitted_class_order_and_custom_threshold_without_label_noise():
    X, y = _binary_data(2, string_labels=True)
    model = LogisticRegression(max_iter=1000).fit(X, y)
    threshold = 0.7

    figure = visualize_logistic(
        model,
        X,
        y,
        steps=5,
        detail="academic",
        threshold=threshold,
        sample_index=6,
    )
    contract = figure.layout.meta["mlektic_math"]
    probabilities = model.predict_proba(X[[6]])[0]
    expected_winner = 1 if probabilities[1] >= threshold else 0

    assert contract["classes"] == model.classes_.tolist()
    assert contract["decision"]["positive_class_label"] == model.classes_[1]
    assert contract["sample"]["winning_class_index"] == expected_winner
    np.testing.assert_allclose(contract["sample"]["model_probabilities"], probabilities)
    np.testing.assert_allclose(contract["sample"]["reconstructed_probabilities"], probabilities)
    assert tuple(figure.layout.scene.zaxis.tickvals) == (0.0, threshold, 1.0)
    assert tuple(figure.layout.scene.zaxis.ticktext) == ("0", "0.7", "1")
    assert figure.layout.scene.zaxis.title.text == "P(class 1 | x)"
    assert [annotation.text for annotation in figure.layout.scene.annotations] == [threshold_label(0.7)]
    assert all(
        [annotation.text for annotation in frame.layout.scene.annotations] == [threshold_label(0.7)]
        for frame in figure.frames
    )
    assert "admitted" not in figure.layout.annotations[-1].text
    assert "not_admitted" not in figure.layout.annotations[-1].text


def test_binary_1d_threshold_label_is_inside_geometry_not_in_probability_ticks():
    X, y = _binary_data(1)
    model = LogisticRegression(max_iter=1000).fit(X, y)

    figure = visualize_logistic(
        model,
        X,
        y,
        steps=4,
        detail="academic",
        threshold=0.65,
    )

    assert tuple(figure.layout.yaxis.ticktext) == ("0", "0.65", "1")
    assert figure.layout.yaxis.title.text == "P(class 1 | x)"
    label = threshold_label(0.65)
    assert label == "<i>τ</i> = 0.65"
    threshold_annotations = [annotation for annotation in figure.layout.annotations if annotation.text == label]
    assert len(threshold_annotations) == 1
    # At the plot's right edge, at the threshold height.
    assert threshold_annotations[0].xref == "x domain"
    assert threshold_annotations[0].x == 1.0
    assert threshold_annotations[0].yref == "y"
    assert threshold_annotations[0].y == pytest.approx(0.65)
    assert all(any(annotation.text == label for annotation in frame.layout.annotations) for frame in figure.frames)


@pytest.mark.parametrize("dimensions", [1, 2])
def test_threshold_figures_send_no_extra_equation_to_mathjax(dimensions):
    # Plotly adds the frames, and runs the fluid controller, only after every
    # MathJax job of the first draw finishes; the threshold must not add one.
    X, y = _binary_data(dimensions)
    model = LogisticRegression(max_iter=1000).fit(X, y)
    plain = visualize_logistic(model, X, y, steps=4)
    figure = visualize_logistic(model, X, y, steps=4, threshold=0.65)

    def equations(fig):
        annotations = [*fig.layout.annotations, *(fig.layout.scene.annotations or ())]
        return sum("$" in str(a.text or "") for a in annotations)

    assert equations(figure) == equations(plain)


@pytest.mark.parametrize(
    ("estimator", "expected_link"),
    [
        (LogisticRegression(max_iter=1000), "softmax"),
        (SGDClassifier(loss="log_loss", max_iter=1000, random_state=19), "ovr"),
    ],
)
def test_multiclass_contract_matches_estimator_link_and_selected_surface(estimator, expected_link):
    X, y = _multiclass_data(2)
    model = estimator.fit(X, y)

    figure = visualize_logistic(
        model,
        X,
        y,
        steps=4,
        detail="academic",
        class_focus="green",
        sample_index=8,
    )
    contract = figure.layout.meta["mlektic_math"]
    selected = int(np.flatnonzero(model.classes_ == "green")[0])

    assert contract["probability_link"] == expected_link
    assert contract["class_focus_index"] == selected
    assert contract["class_focus_label"] == "green"
    np.testing.assert_allclose(
        contract["sample"]["reconstructed_probabilities"],
        model.predict_proba(X[[8]])[0],
        atol=1e-10,
    )
    surface_visibility = [trace.visible for trace in figure.data[1:4]]
    assert surface_visibility == [index == selected for index in range(3)]
    assert f"class focus c_{selected} ({selected + 1}/3)" in figure.layout.title.text
    rendered_math = " ".join(str(annotation.text) for annotation in figure.layout.annotations)
    assert r"\quadp" not in rendered_math
    assert rf"\text{{For }}c_{{{selected}}}" in rendered_math


def test_logistic_parameter_interpolation_is_mathematically_synchronized():
    X, y = _binary_data(1)
    model = LogisticRegression(max_iter=1000).fit(X, y)
    history = fit_history_logistic(model, X, y, steps=9, mode="final_interp")

    scores = history["grid"]["x1_grid"][None, :] * history["w_hist"][:, 0, None]
    scores = scores + history["b_hist"][:, None]
    np.testing.assert_allclose(history["p_line_hist"], _sigmoid(scores), atol=1e-12)
    assert history["metadata"]["source_detail"]["interpolation_target"] == "parameters"


def test_incremental_logistic_replay_ends_at_the_exact_fitted_estimator():
    X, y = _binary_data(1)
    model = SGDClassifier(loss="log_loss", max_iter=12, random_state=17).fit(X, y)
    history = fit_history_logistic(model, X, y, steps=7, max_frames=4, smooth=None)

    np.testing.assert_allclose(history["w_hist"][-1], model.coef_[0])
    np.testing.assert_allclose(history["b_hist"][-1], model.intercept_[0])
    np.testing.assert_allclose(
        history["p_line_hist"][-1],
        model.predict_proba(history["grid"]["x1_grid"].reshape(-1, 1))[:, 1],
    )
    assert history["metadata"]["final_state_matches_estimator"] is True
    assert history["metadata"]["displayed_state_origins"][-1] == "fitted_estimator"
    assert history["metadata"]["source_detail"]["replayed_states"] == 6


def test_scaled_logistic_interpolation_matches_original_space_coefficients():
    X, y = _binary_data(1)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
    history = fit_history_logistic(
        model,
        X,
        y,
        steps=7,
        mode="final_interp",
        display_space="original",
    )

    grid = history["grid"]["x1_grid"]
    scores = grid[None, :] * history["w_hist"][:, 0, None] + history["b_hist"][:, None]
    np.testing.assert_allclose(history["p_line_hist"], _sigmoid(scores), atol=1e-10)
    assert history["metadata"]["coefficient_space"] == "original"


def test_multiclass_parameter_interpolation_matches_resolved_probability_link():
    X, y = _multiclass_data(1)
    model = LogisticRegression(max_iter=1000).fit(X, y)
    history = fit_history_logistic(model, X, y, steps=6, mode="final_interp")

    grid = history["grid"]["x1_grid"].reshape(-1, 1)
    for frame in range(history["w_hist"].shape[0]):
        scores = grid @ history["w_hist"][frame] + history["b_hist"][frame]
        expected = multiclass_probabilities(scores, history["probability_link"])
        np.testing.assert_allclose(history["p_curves_hist"][frame], expected, atol=1e-12)


def test_complete_regularization_contract_is_conservative_and_estimator_backed():
    X, y = _linear_data(2)
    model = SGDRegressor(penalty="elasticnet", alpha=0.02, l1_ratio=0.3, random_state=3).fit(X, y)

    figure = visualize_lr(model, X, y, steps=4, detail="complete")
    regularization = figure.layout.meta["mlektic_math"]["regularization"]

    assert regularization["type"] == "elasticnet"
    assert regularization["strength_parameter"] == {"name": "alpha", "value": 0.02}
    assert regularization["l1_ratio"] == 0.3
    assert regularization["intercept_penalty"] == "not introspected"
    assert "exact internal normalization is not claimed" in regularization["claim"]


def test_closed_form_nd_shows_default_empirical_path_curve_without_calling_it_optimizer_loss():
    X, y = _linear_data(6)
    model = LinearRegression().fit(X, y)

    figure = visualize_lr(model, X, y, steps=8, max_frames=5, theme="classic", show_diagnostics=False)
    semantics = figure.layout.meta["mlektic_history"]["loss_display_semantics"]

    assert figure.data[0].uid == "LOSS_LINE"
    assert figure.data[0].name == "Interpolation MSE"
    assert figure.layout.xaxis2.title.text == "Interpolation progress"
    assert figure.layout.yaxis2.title.text == "MSE"
    assert semantics["axis_label"] == "Empirical MSE along interpolation"
    assert semantics["visible_axis_label"] == "MSE"
    assert figure.layout.yaxis2.domain == (0.12, 0.68)
    assert figure.layout.height == 640
    assert semantics["optimizer_loss"] is False
    assert semantics["role"] == "empirical evaluation along a synthetic interpolation"
    assert semantics["smoothing"] is None
    assert "already a smooth mathematical path" in figure.layout.meta["mlektic_history"]["smoothing"]["reason"]
    assert any("INTERP. MSE" in annotation.text for annotation in figure.layout.annotations)
    np.testing.assert_allclose(figure.frames[-1].data[0].y[-1], np.mean((y - model.predict(X)) ** 2))


def test_nd_fitted_contributions_wrap_without_horizontal_truncation():
    X, y = _linear_data(6)
    names = ["attendance", "assignments", "projects", "sleep", "practice", "prior_score"]
    model = LinearRegression().fit(X, y)

    figure = visualize_lr(
        model,
        X,
        y,
        steps=4,
        detail="complete",
        feature_names=names,
        sample_index=7,
    )
    calculation = next(
        annotation.text
        for annotation in figure.layout.annotations
        if annotation.y < 0 and r"\begin{aligned}" in annotation.text
    )

    assert calculation.count(r"\\[4pt]") == 3
    assert all(rf"x_{{{index}}}" in calculation for index in range(1, 7))
    assert all(name not in calculation for name in names)
    assert figure.layout.meta["mlektic_math"]["feature_space"]["input_feature_names"] == names
    assert "display truncated" not in calculation


def test_high_dimensional_panel_wraps_a_bounded_selection_and_discloses_omissions():
    X, y = _linear_data(20)
    model = LinearRegression().fit(X, y)

    figure = visualize_lr(
        model,
        X,
        y,
        steps=3,
        detail="academic",
        feature_names=[f"feature_{index + 1}" for index in range(20)],
    )
    calculation = next(
        annotation.text
        for annotation in figure.layout.annotations
        if annotation.y < 0 and r"\begin{aligned}" in annotation.text
    )

    assert calculation.count(r"\underbrace") == 9
    assert calculation.count(r"\\[4pt]") == 4
    assert any("Showing 9 of 20 contributions" in annotation.text for annotation in figure.layout.annotations)
    assert "every value remains available" not in calculation


def test_high_dimensional_omission_notice_is_separated_from_fitted_value():
    X, y = _linear_data(10)
    model = LinearRegression().fit(X, y)

    figure = visualize_lr(
        model,
        X,
        y,
        steps=3,
        detail="complete",
        feature_names=[f"feature_{index + 1}" for index in range(10)],
    )
    calculation = next(
        annotation
        for annotation in figure.layout.annotations
        if annotation.y < 0 and r"\begin{aligned}" in annotation.text
    )
    notice = next(
        annotation
        for annotation in figure.layout.annotations
        if "Showing 9 of 10 contributions" in annotation.text
    )
    plot_height = figure.layout.height - figure.layout.margin.t - figure.layout.margin.b

    # Five visual equation rows reserve 148 px. With a 32 px notice, the
    # extra disclosure gap keeps their boxes at least 28 px apart.
    center_distance = abs(float(notice.y) - float(calculation.y)) * plot_height
    assert center_distance >= 117.5


def test_logistic_interpolation_can_show_empirical_path_without_optimizer_claims():
    X, y = _binary_data(2)
    model = LogisticRegression(max_iter=1000).fit(X, y)

    figure = visualize_logistic(model, X, y, steps=6, show_loss=True)
    loss_trace = next(trace for trace in figure.data if trace.uid == "LOSS_LINE")
    semantics = figure.layout.meta["mlektic_history"]["loss_display_semantics"]

    assert loss_trace.name == "Interpolation log-loss"
    assert figure.layout.yaxis.title.text == "Log-loss"
    assert semantics["axis_label"] == "Empirical log-loss along interpolation"
    assert semantics["visible_axis_label"] == "Log-loss"
    assert semantics["optimizer_loss"] is False
    assert semantics["smoothing"] is None


def test_logistic_default_regularization_reports_effective_l2_not_deprecation_sentinel():
    X, y = _binary_data(2)
    model = LogisticRegression(max_iter=1000).fit(X, y)

    figure = visualize_logistic(model, X, y, steps=3, detail="complete")
    regularization = figure.layout.meta["mlektic_math"]["regularization"]

    assert regularization["type"] == "l2"
    line = next(str(item.text) for item in figure.layout.annotations if "Regularization:" in str(item.text))
    assert line.startswith("$") and line.endswith("$") and line.count("$") == 2
    assert r"R(\boldsymbol{\theta})=\lambda\lVert\boldsymbol{\theta}\rVert_2^2" in line
    if "alpha" in model.get_params():
        # Scikit-learn 1.10+: C is deprecated and the default strength is alpha = 1/C.
        assert regularization["strength_parameter"] == {"name": "alpha", "value": 1.0}
        assert r"\alpha=1.0" in line
    else:
        assert regularization["strength_parameter"]["name"] == "C"
        assert regularization["strength_parameter"]["meaning"] == "inverse strength"
        assert r"C=1.0" in line


@pytest.mark.parametrize(
    ("parameters", "expected_type", "expected_strength"),
    [
        ({"C": 0.5}, "l2", "C"),
        ({"C": np.inf}, "none", None),
        ({"l1_ratio": 1.0, "solver": "saga"}, "l1", None),
        ({"alpha": 0.0}, "none", None),
        ({"alpha": 2.0, "l1_ratio": 0.5, "solver": "saga"}, "elasticnet", "alpha"),
    ],
)
def test_logistic_regularization_follows_the_effective_scikit_learn_parameters(
    parameters, expected_type, expected_strength
):
    from mlektic.mathematics import _regularization_contract

    available = LogisticRegression().get_params()
    if available.get("penalty", "deprecated") != "deprecated":
        pytest.skip("before scikit-learn 1.8 the penalty argument selects the family")
    if any(name not in available for name in parameters):
        pytest.skip("parameter not available in this scikit-learn version")
    regularization = _regularization_contract(LogisticRegression(**parameters), family="logistic")
    assert regularization["type"] == expected_type
    if expected_strength is not None:
        assert regularization["strength_parameter"]["name"] == expected_strength


def test_all_detail_levels_share_the_hybrid_latex_math_band_and_smooth_motion():
    X, y = _linear_data(1)
    model = SGDRegressor(max_iter=12, random_state=5).fit(X, y)

    classic = visualize_lr(model, X, y, steps=5, theme="classic")
    academic = visualize_lr(model, X, y, steps=5, detail="academic", theme="classic")
    complete = visualize_lr(model, X, y, steps=5, detail="complete", theme="classic")

    assert len(classic.frames) == len(academic.frames)
    assert len(classic.data) == len(academic.data)
    for figure in (classic, academic, complete):
        equation = figure.data[3]
        assert equation.uid == "NUMERIC_EQUATION"
        assert equation.xaxis == "x4"
        assert equation.yaxis == "y4"
        assert equation.text[0].startswith("$\\hat{y}=")
        assert figure.frames[0].data[2].text != figure.frames[-1].data[2].text
        assert figure.layout.yaxis.domain[1] < figure.layout.yaxis4.domain[0]
        assert figure.layout.updatemenus[0].buttons[0].args[1]["frame"]["redraw"] is False
        assert all(not frame.layout.to_plotly_json() for frame in figure.frames)

        fitted_equation = figure.frames[-1].data[2].text[0]
        assert f"({model.coef_[0]:.4f})" in fitted_equation
        assert f"({model.intercept_[0]:.4f})" in fitted_equation
        assert figure.layout.meta["mlektic_history"]["final_state_matches_estimator"] is True
        assert figure.layout.sliders[0].steps[-1].label == "fitted"

    panel_annotations = [
        annotation
        for annotation in academic.layout.annotations
        if "Fitted-model derivation" in annotation.text
    ]
    assert len(panel_annotations) == 1
    assert panel_annotations[0].y < 0


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"detail": "dense"}, ValueError, "detail"),
        ({"show_objective": "sometimes"}, TypeError, "show_objective"),
        ({"show_regularization": 1}, TypeError, "show_regularization"),
        ({"feature_names": ["only_one"]}, ValueError, "feature_names"),
        ({"sample_index": 1000}, ValueError, "sample_index"),
    ],
)
def test_linear_phase1_options_fail_early(kwargs, error, match):
    X, y = _linear_data(2)
    model = LinearRegression().fit(X, y)
    with pytest.raises(error, match=match):
        visualize_lr(model, X, y, steps=3, **kwargs)


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.1, 1.1, "0.5"])
def test_invalid_binary_threshold_is_rejected(threshold):
    X, y = _binary_data(1)
    model = LogisticRegression().fit(X, y)
    with pytest.raises((TypeError, ValueError), match="threshold"):
        visualize_logistic(model, X, y, steps=3, threshold=threshold)
