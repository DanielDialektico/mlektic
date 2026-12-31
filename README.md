# Mlektic

Mlektic is an interactive Python library for learning the mathematics of fitted machine-learning models. It connects Scikit-learn linear and logistic estimators and PyTorch networks to Plotly views of model geometry, parameters, probabilities, training records, and individual predictions.

Its central rule is simple: an animation must say where its states came from. A sequence reconstructed over a cloned estimator is labeled as a replay. A baseline-to-model path is labeled as synthetic interpolation. Only states observed during the actual training process are called recorded.

## What Mlektic provides

- Linear regression in 1D, 2D, and high-dimensional report views.
- Binary and multiclass logistic regression in 1D, 2D, and high-dimensional views.
- Model-aware prediction explanations with mathematical substitution.
- Original/scaled coefficient views for recognized affine Scikit-learn pipelines.
- Explicit history provenance, retained checkpoint coordinates, and smoothing metadata.
- Optional academic and complete tabular derivations with estimator-verified contributions, probabilities, objectives, feature spaces, and conservative regularization semantics.
- Fluid native and hybrid Plotly animation without presenting visual subframes as optimizer updates.
- PyTorch architecture, computational graph, training, parameter, activation, forward-pass report, and prediction views.
- PyTorch Mathematical Corpus (`mlektic.corpus`): hierarchical block-graph IR, multi-stage training/evaluation photographs (`MathObserver`), configurable depth policies, extensible block definitions, and a standalone interactive KaTeX HTML codex viewer with Da Vinci default skin, `Forward f(x)` ↔ `Backward ∇L` autograd flow, and snapshot trajectory sparklines.
- Complete HTML export with explicit Plotly and MathJax dependency choices.

## Installation

```bash
pip install -e .
```

PyTorch support is optional:

```bash
pip install -e ".[torch]"
```

Notebook, documentation, and maintainer environments are explicit:

```bash
pip install -e ".[notebooks]"
pip install -e ".[docs]"
pip install -e ".[dev,torch]"
```

Core dependencies are NumPy, Scikit-learn, and Plotly. Notebook-specific IPython functionality is loaded only when requested.

## Quick dispatch

If you are unsure which visualizer fits your model, ask Mlektic or call the unified dispatcher:

```python
import mlektic

mlektic.suggest_views(model)        # ordered tuple of recommended view names
fig = mlektic.visualize(model, X, y)  # routes sklearn estimators, Pipelines, and torch.nn.Module
```

## Linear regression quickstart

```python
import numpy as np
from sklearn.linear_model import SGDRegressor

from mlektic import visualize_lr

X = np.linspace(-2, 2, 80).reshape(-1, 1)
y = 1.5 + 2.2 * X[:, 0]

model = SGDRegressor(max_iter=200, random_state=7).fit(X, y)

fig = visualize_lr(
    model,
    X,
    y,
    steps=100,          # K reconstructed checkpoints
    max_frames=30,      # N displayed checkpoints
    smooth="ema",
    animation_mode="auto",
)
fig.show()
```

`SGDRegressor` supports `partial_fit`, so Mlektic constructs a replay over a clone. Because replay settings cannot reproduce every private detail of the original `fit()`, the final state is the exact supplied estimator and is explicitly labeled `fitted`; earlier states remain labeled as reconstructed replay. The figure shows N/K and preserves both retained coordinates and state origins.

For a non-incremental estimator:

```python
from sklearn.linear_model import LinearRegression

closed_form_model = LinearRegression().fit(X, y)
fig = visualize_lr(closed_form_model, X, y, steps=30)
```

This path is a synthetic interpolation from a documented baseline to the fitted model. The slider uses interpolation progress rather than “training step.”

To see how such a model *could* learn, `visualize_lr_descent` runs real gradient descent on the same objective (one input; `LinearRegression`, `Ridge`, or `RidgeCV`). It shows the line moving through the data next to the path of `θ = (θ₀, θ₁)` over the level curves of `J`. The run is labelled as simulated and ends at the estimator's own solution `θ*`, drawn as a star:

```python
from mlektic import visualize_lr_descent

visualize_lr_descent(closed_form_model, X, y)                       # η = 1/L, every row per step
visualize_lr_descent(closed_form_model, X, y, scale_features=True)  # circular level curves
visualize_lr_descent(closed_form_model, X, y, batch_size=8)         # stochastic mini-batches
```

## Logistic regression quickstart

```python
from sklearn.linear_model import LogisticRegression

from mlektic import visualize_logistic

labels = np.where(X[:, 0] >= 0, "accepted", "rejected")
classifier = LogisticRegression().fit(X, labels)

fig = visualize_logistic(
    classifier,
    X,
    labels,
    steps=30,
    multiclass_link="auto",
)
fig.show()
```

Binary views connect the linear score, sigmoid probability, fitted class order, and decision. Multiclass views resolve supported Softmax or normalized one-vs-rest probability semantics and retain the estimator's `classes_` ordering.

## Supervised lessons

Each lesson animates one idea and ends at (or marks) the fitted estimator's own state:

```python
from mlektic import (visualize_bias_variance, visualize_boosting, visualize_calibration,
                     visualize_gaussian_classifier, visualize_knn, visualize_perceptron, visualize_regularization,
                     visualize_svm, visualize_svm_lift, visualize_threshold, visualize_tree)

visualize_regularization(Lasso(alpha=0.3).fit(X2, y), X2, y)          # penalty region touching the RSS contours
visualize_bias_variance(x, y, degrees=range(1, 13))                   # training vs validation error per degree
visualize_threshold(LogisticRegression().fit(X_tr, y_tr), X_te, y_te) # ROC, precision–recall, confusion matrix
visualize_tree(DecisionTreeClassifier(max_depth=4).fit(X2, c), X2, c) # the tree cut at every depth
visualize_boosting(GradientBoostingRegressor().fit(x1, y), x1, y)     # staged_predict, stage by stage
visualize_knn(KNeighborsClassifier(7).fit(X2, c), X2, c)              # regions as k grows
visualize_svm(SVC(kernel="rbf").fit(X2, b), X2, b)                    # margins as C rises
visualize_svm_lift(SVC(kernel="rbf").fit(X2, b), X2, b)               # the boundary as a flat cut through f(x) in 3D
visualize_calibration(model, X_te, y_te)                              # reliability diagram, bin by bin
visualize_gaussian_classifier(QuadraticDiscriminantAnalysis().fit(X2, c), X2, c)  # class Gaussians from more data
visualize_perceptron(Perceptron(), X2, b)                             # one partial_fit update per frame
```

## Unsupervised lessons

These lessons animate how an unsupervised method reaches its solution, ending at the fitted estimator's own result where scikit-learn records one:

```python
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from mlektic import visualize_gmm, visualize_kmeans, visualize_pca

visualize_kmeans(KMeans(3, n_init=1, random_state=7).fit(X2), X2)   # assign / update, Voronoi cells, inertia
visualize_pca(PCA().fit(X2), X2)                                    # a direction turning to the largest variance
visualize_gmm(GaussianMixture(3, random_state=0).fit(X2), X2)       # EM: responsibilities, 1σ/2σ ellipses, log-likelihood
visualize_dbscan(DBSCAN(eps=0.2).fit(X2), X2)                      # clusters growing through core points
visualize_hierarchical(AgglomerativeClustering(4).fit(X2), X2)      # a falling cut through the dendrogram
visualize_tsne(X, labels)                                           # exact t-SNE, reimplemented and labelled so
visualize_umap(X, labels)                                           # UMAP, reimplemented and labelled so
visualize_kmeans_selection(KMeans(4).fit(X2), X2)                   # elbow and silhouette for every k
visualize_pca_reconstruction(PCA().fit(D), D, image_shape=(8, 8))   # rebuilt from k components, with the scree plot
visualize_autoencoder(model, model.encoder, X, recorder.to_history(), labels)  # latent codes per checkpoint
```

K-Means replays Lloyd's algorithm from scikit-learn's own seeding and the mixture replays scikit-learn's own EM one iteration at a time; with `n_init=1` and an integer `random_state` both reproduce the fit exactly. DBSCAN follows scikit-learn's expansion order and ends on its labels. scikit-learn exposes no intermediate t-SNE embeddings, so `visualize_tsne` runs its own exact t-SNE and says so; `visualize_umap` does the same for UMAP, without needing `umap-learn`. `layout.meta` records whether each replay reached the estimator's result.

## Academic mathematical detail

The default `detail="essential"` keeps the compact main figure and full machine-readable contract. Use `"academic"` for a fitted-model derivation or `"complete"` for objective, metrics, preprocessing, regularization, and optimizer caveats:

```python
academic_linear = visualize_lr(
    closed_form_model,
    X,
    y,
    detail="complete",
    feature_names=["study_hours"],
    sample_index=12,
)

academic_logistic = visualize_logistic(
    classifier,
    X,
    labels,
    detail="academic",
    threshold=0.65,
    sample_index=12,
)
```

With three or more inputs, `visualize_lr` adds animated coefficient bars, predicted-vs-observed, and residual panels below the equation (`show_diagnostics="auto"`, the default; pass `False` to leave them out).

With one input, every logistic figure marks the decision point `x*`, where the probability curve crosses the threshold, and moves it with the curve. Logistic figures show the log-loss panel and metric cards by default, as linear figures do (`show_loss=False` hides them).

The added panel is explicitly a **fitted-model derivation**. It stays fixed while the existing animation shows its replayed or interpolated states, preserving fluid hybrid motion. In one-dimensional linear regression, every detail level uses the same evolving LaTeX fitted equation in a reserved band above the axes; metric cards remain in their side column and the equation never covers the data. The machine-readable calculation is available in every detail level:

```python
contract = academic_linear.layout.meta["mlektic_math"]
contract["sample"]["contributions"]
contract["sample"]["matches_model"]
contract["objective"]
contract["regularization"]
```

For affine preprocessing, Mlektic verifies the transformation and can express coefficients in original units. For a non-affine transformation such as polynomial expansion, it shows transformed-feature mathematics and uses `get_feature_names_out` for auditable metadata when available; displayed equations retain canonical symbols such as `x_1`, `x_1^2`, and `x_1*x_2`, while `feature_names` labels only the input axes. It does not invent a raw-space coefficient vector.

Linear refers to linearity in the fitted coefficients, not necessarily in the original input. A pipeline with `PolynomialFeatures(2)` fits `theta_0 + theta_1*x + theta_2*x^2`, which is linear in theta but correctly appears as a parabola against the original `x`. Its separate `Interpolation MSE` is empirical evaluation along a declared baseline-to-model parameter path, not gradient-descent history.

For multiclass views, `class_focus` accepts a fitted class label or zero-based index and keeps one probability curve or surface visible. The title reports `1/K`, while the complete fitted class order remains in metadata:

```python
focused = visualize_logistic(
    multiclass_model,
    X_multiclass,
    y_multiclass,
    detail="academic",
    class_focus="setosa",
)
```

With two inputs, multiclass probabilities are drawn from above instead of as overlapping 3D surfaces: each class colours the inputs where it is the most probable, a line marks every decision boundary, and the data points keep their class colour. This regions view is the default (`probability_view="auto"`); the 3D surfaces remain available:

```python
surfaces = visualize_logistic(model_2d, X_2d, y_2d, probability_view="surfaces")
```

`show_objective="auto"` enables the empirical objective in academic/complete detail. `show_regularization="auto"` enables its summary in complete detail. Mlektic reports only public penalty settings (`penalty`, `alpha` or inverse-strength `C`, and `l1_ratio`) and labels unknown private normalization or intercept-penalty behavior as not introspected.

## Prediction explanations

```python
from mlektic import explain_lr_prediction, explain_logistic_prediction

linear_explanation = explain_lr_prediction(
    closed_form_model,
    X,
    y,
    x_query=[[1.25]],
)

logistic_explanation = explain_logistic_prediction(
    classifier,
    X,
    labels,
    x_query=[[0.75]],
    show_class_labels=False,
)
```

The explainers always compute the estimator output. Supplied `yhat`, `p_hat`, or `y_hat` values are verified by default:

```python
predicted = closed_form_model.predict([[1.25]])[0]
fig = explain_lr_prediction(
    closed_form_model,
    X,
    y,
    x_query=[[1.25]],
    yhat=predicted,
)
```

Use `prediction_source="provided"` only for an intentional counterfactual lesson. The figure will identify it as user-provided. Queries outside any observed per-feature training range are marked as extrapolations and remain visible in 1D/2D plots.

Logistic figures use class indices by default. In a binary explanation, the displayed sigmoid value is `p_1`, the output compares `(p_0, p_1)`, and the winning index is reported without semantic labels. Set `show_class_labels=True` to append fitted labels from `classes_` to the indexed axes, legends, and winning class. Labels and fitted order remain available in `layout.meta` in either mode. For two features, observed class targets are plotted numerically at 0 and 1, the trained model is a probability surface, and the decision boundary is the line where that surface crosses `p_1 = 0.5`.

## History contract

Tabular history payloads expose an auditable contract:

```python
history["metadata"]
# {
#   "source": "replayed" | "interpolated",
#   "requested_mode": "auto",
#   "resolved_mode": "iterative",
#   "requested_steps": 100,
#   "training_total_steps": 200,
#   "captured_steps": 100,
#   "displayed_steps": 30,
#   "step_indices": array([...]),
#   "displayed_step_indices": array([...]),
#   "final_state_matches_estimator": False,
#   "display_space": "original",
#   "smoothing": {"method": "ema", "beta": 0.85},
#   "warnings": [...],
# }
```

Time vocabulary:

- **T** — actual/reported training updates, when known.
- **K** — semantic checkpoints recorded or constructed before display sampling.
- **N** — retained checkpoints displayed after sampling.
- **q** — perceptual intervals inserted between displayed checkpoints.
- **F** — Plotly visual frames; these are not additional optimizer updates.

Read [History provenance and time semantics](codeasdoc/history_semantics.rst) before interpreting convergence from an animation.

## Raw and displayed loss

```python
history["loss_raw"]
history["loss_display"]
history["loss_hist"]       # backward-compatible alias of loss_display
```

EMA never overwrites the empirical series. It is applied to reconstructed replays, where successive updates may be visually noisy. Synthetic interpolation already defines a smooth mathematical path, so its visible empirical MSE or log-loss remains raw and reaches the exact fitted endpoint. Curves and metric cards state `Replay`, `Interpolation`, or `EMA` semantics explicitly; metadata records the quantity, role, smoothing decision, and that it is not an introspected private optimizer loss.

## Animation controls

Important linear controls include:

- `animation_mode="auto" | "native" | "hybrid"`
- `frame_duration`
- `transition_duration`
- `fps`
- `interpolation_frames`
- `max_frames`
- `frame_step`

`auto` uses hybrid trace-only motion for one-dimensional linear regression and native animation elsewhere. Hybrid subframes improve continuity; semantic labels advance only at retained checkpoints. The symbolic definition is fixed and the numerical fitted equation is another synchronized LaTeX trace in a reserved math band, so playback does not require layout redraws.

Important shared history controls include:

- `mode="auto" | "iterative" | "final_interp"`
- `baseline="mean" | "zeros"` for linear interpolation
- `baseline="prior" | "uniform"` for logistic interpolation
- `display_space="original" | "scaled"`
- `smooth=None | "ema"`
- built-in metric sequences or custom callable mappings
- `show_history_context=True | False` to show or hide only the provenance/N-K
  subtitle; the slider and `layout.meta` always retain the context

Unsupported values fail early with an English error. Explicit iterative mode requires an estimator with `partial_fit`.

## PyTorch neural networks

```python
import torch
from torch import nn

from mlektic import (
    TorchTrainingRecorder,
    explain_nn_prediction,
    visualize_nn_architecture,
    visualize_nn_backpropagation,
    visualize_nn_decision,
    visualize_nn_gradient_flow,
    visualize_nn_graph,
    visualize_nn_hyperparameters,
    visualize_nn_representation,
    visualize_nn_training,
    visualize_nn_training_step,
    visualize_nn_weights,
)

network = nn.Sequential(
    nn.Linear(4, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
)
inputs = torch.randn(32, 4)
targets = torch.randint(0, 2, (32, 1), dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
recorder = TorchTrainingRecorder(
    network,
    optimizer=optimizer,
    loss_fn=criterion,
    record_every=5,
)

for epoch in range(100):
    optimizer.zero_grad()
    predictions = network(inputs)
    loss = criterion(predictions, targets)
    loss.backward()
    optimizer.step()
    recorder.record(
        step=epoch + 1,
        loss=loss,
        predictions=predictions,
        targets=targets,
        task="classification",
    )

recorder.close()
history = recorder.to_history()

architecture = visualize_nn_architecture(network, inputs[:1], history=history)
graph = visualize_nn_graph(network, inputs[0], history, max_frames=12)
training = visualize_nn_training(history, max_frames=12)
weights = visualize_nn_weights(history, max_frames=12)
prediction = explain_nn_prediction(network, inputs[0], history=history)
backpropagation = visualize_nn_backpropagation(
    network,
    history,
    input_sample=inputs[:1],
    max_frames=12,
)
hyperparameters = visualize_nn_hyperparameters(
    network,
    optimizer=optimizer,
    loss_fn=criterion,
)
hinton = visualize_nn_weights(history, style="hinton")
gradient_flow = visualize_nn_gradient_flow(history)
step = visualize_nn_training_step(network, inputs[0], targets[0], criterion, history)
# With two input features (or any two of them, the others held at their median):
decision = visualize_nn_decision(network, inputs, history, targets=targets, features=(0, 1))
representation = visualize_nn_representation(network, inputs, history, targets=targets)
```

Call ``record`` at one consistent point in the loop. The recommended placement
shown above is after ``optimizer.step()`` and before the next
``optimizer.zero_grad()``: the retained parameters are post-step, while the
loss, predictions, activations, and gradients describe the forward/backward
observation that produced that update. Recorder schema version 2 preserves
this temporal distinction in metadata.

The neural figures deliberately separate questions instead of overloading one
canvas:

- architecture and execution-block views explain structure;
- the dense graph explains recorded parameter and signal evolution;
- training, weights, activations, backpropagation, and loss-slice views explain
  complementary parts of optimization;
- ``explain_nn_prediction`` uses the fitted model through distinct Input,
  Substitution, and Output stages, without mixing prediction with training;
- ``visualize_nn_decision`` shows *what* the network learns: its output on a
  plane of two input features, built from the hidden units and their readout
  weights, at every retained checkpoint;
- ``visualize_nn_representation`` shows *why* it works: the input plane pushed
  through every affine map and activation until a line separates the classes;
- ``visualize_nn_training_step`` shows *how* it learns: one example through
  forward, per-sample loss, backpropagated deltas, edge gradients, and update;
- ``visualize_nn_gradient_flow`` compares recorded gradient norms per layer,
  showing vanishing or exploding gradients at a glance;
- ``visualize_nn_weights(style="hinton")`` draws large weight matrices as
  Hinton diagrams instead of truncated LaTeX;
- ``visualize_nn_hyperparameters`` lists the effective module, optimizer,
  objective, and scheduler settings with their mathematical roles.

``max_frames``, ``max_layers``, ``max_parameters``, and related bounds reduce
only the rendered lesson. They do not remove captured history or change model
execution. Omitted tensors and layers are disclosed explicitly in dedicated
layout rows, and the complete counts remain available in ``layout.meta``.
Convolutional, recurrent, attention, branched, shared, or functional execution
graphs use the complete block topology when a dense neuron view would be
misleading. See the Sphinx neural lesson and
``notebooks/qa/qa_08_neural_structures.ipynb`` for the exhaustive human visual
matrix.

## PyTorch Mathematical Corpus

`mlektic.corpus` captures any PyTorch model or function into a hierarchical block-graph IR with optional multi-stage numerical snapshots and an interactive standalone HTML/KaTeX codex viewer:

```python
from mlektic.corpus import build_math_corpus, display_corpus_html, export_corpus_html

doc = build_math_corpus(network, inputs[:2], loss_fn=criterion, optimizer=optimizer, theme="davinci")
export_corpus_html(doc, "model_corpus.html")   # standalone file (KaTeX loaded from CDN)
display_corpus_html(doc, height=760)           # isolated iframe for notebooks
```

## HTML export

```python
from mlektic import export_figure

path = export_figure(
    fig,
    "linear-lesson.html",
    include_plotly="inline",
    include_mathjax="cdn",
    responsive=False,
    auto_play=False,
)
```

The default inlines Plotly but loads MathJax from a CDN. The Plotly runtime is offline-capable; equation rendering still requires network access. Passing `include_mathjax=False` preserves the LaTeX source but does not guarantee rendered equations. Fully self-contained MathJax is not currently promised.

## Visual themes, formats, and sizes

Figures keep their pixel composition (1100 px wide by default). In a narrower
notebook pane or page, a figure scales itself down as a whole, never up, so
nothing scrolls out of view; hover, the slider, and the buttons keep working
(`fit_width=True`, the default; `fit_width=False` keeps the exact width and lets
the pane scroll). Phase 3 adds independent, opt-in visual axes:

```python
academic_dashboard = visualize_lr(
    model,
    X,
    y,
    theme="academic",
    format="dashboard",
    density="academic",
    size="notebook",
    responsive=True,
)
```

- `theme` controls color, typography, and line/marker styling: `classic`,
  `academic`, `classroom`, `compact`, or `accessible`. `classroom` remains a
  backward-compatible alias of `academic`; use a canvas `size` instead of
  enlarging axes and annotations. The skins `aurora`, `editorial`,
  `blueprint`, `dusk`, `chalkboard`, `davinci`, `ember`, and `lumen` only repaint:
  every element keeps its classic position. `aurora` adds motion cues (a
  trail of earlier model states, a loss-progress marker, and equation numbers
  coloured by their direction of change); its muted sibling `dusk`, the
  default theme, keeps the marker and the equation colours but draws no
  trail, only the current state of each curve;
  `chalkboard` (framed slate) and `davinci` (old paper) use handwritten
  typefaces; `ember` and its classic-coloured sibling `lumen` also show each
  point's residual shrinking as the model learns. Equations always keep
  MathJax's font.
- `format` controls composition: interactive `dashboard`, space-conscious
  `compact`, or static final-state `report`.
- `density` is a compatible alias for tabular mathematical `detail`.
- `size` accepts `default`, `compact`, `notebook`, `wide`, or `classroom`;
  `classroom` is a compatibility alias of `wide`, and explicit `width` and
  `height` override the preset.
- `responsive=True` scales the selected composition. Choose another `format`
  when structural reflow is needed.
- `reduced_motion=True` provides the exact final displayed state without
  playback controls.

`dashboard` and `compact` retain every selected animation frame, Play/Pause,
and fluid motion. Every animated figure also has a **Step** button that
shows one frame at a time, always after Play and Pause: right below Play, in
Play's own style and size, or after Pause when only one row fits. Prediction
explanations keep their distinct Input, Substitution, Output, and Reset
controls and open on the Output stage, with every card filled. Only `report` and `reduced_motion`
intentionally create a static view. The `accessible` theme uses marker symbols
and line dashes in addition to color.

Equations, metric readouts, and prediction annotations are intentionally
borderless. Fixed annotation rectangles do not resize reliably around MathJax
or long numeric values; controls and legends retain their own backgrounds.

Every resolved choice and token is inspectable in
`figure.layout.meta["mlektic_visual"]`. `export_figure()` inherits responsive
behavior from this metadata when its `responsive` argument is omitted. See the
[visual design guide](codeasdoc/visual_design.rst) and the
[Phase 3 implementation record](mejoras/10_phase_3_implementation_record.md).

## Project architecture

```text
src/mlektic/
  api/              public orchestration and export
  services/         history service facades
  adapters/         Scikit-learn estimator/pipeline normalization
  domain/           validated config and payload contracts
  history/          replay, interpolation, metrics, sampling, provenance
  visualization/    linear, logistic, neural Plotly builders
  neural/           recorder, introspection, reports
  utils/            numerical and probability helpers
```

See [Architecture](codeasdoc/architecture.rst), [API reference](codeasdoc/api_reference.rst), [compatibility](codeasdoc/compatibility.rst), and [limitations](codeasdoc/limitations.rst).

## Testing

```bash
pytest
python -m ruff check src tests scripts codeasdoc
python scripts/validate_notebook_policy.py
```

Canonical notebooks are separated by audience:

- [`notebooks/learn`](notebooks/learn) contains focused student lessons;
- [`notebooks/qa`](notebooks/qa) contains 308 stable human visual-QA cases across
  model families, dimensionalities, data regimes, parameters, hyperparameters,
  provenance, motion, predictions, themes, formats, density, and sizes;
- [`notebooks/archive`](notebooks/archive) preserves earlier phase notebooks and
  inventories the large local exploratory notebooks without deleting them.

Regenerate and validate the canonical suite with:

```bash
python scripts/generate_notebooks.py
python scripts/execute_notebooks.py --group smoke
```

Every new or materially changed public documentation page must add a new,
separately executable visual cell with a stable case ID to the corresponding QA
notebook. This contract is enforced by CI; see
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Documentation

Build Sphinx locally:

```bash
sphinx-build -W -b html codeasdoc codeasdoc/_build/html
```

Canonical new documentation, docstrings, error messages, tests, and planning records are English-first.

The course notation reference, in Spanish, is `course/notacion_matematica.html`:
a standalone page that defines every symbol the figures use and where each one
appears. Open it in any browser.

## Contributing

Before adding a visual feature:

1. define whether its states are recorded, replayed, or interpolated;
2. define the exact mathematics and estimator assumptions;
3. preserve raw values and source coordinates;
4. add invariant tests before screenshot tests;
5. keep the classic default stable unless a versioned change is approved;
6. document unsupported cases explicitly.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
