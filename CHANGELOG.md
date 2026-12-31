# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Changed — new defaults
These defaults change what an unmodified call draws. Each one can be turned
back off with one argument.
- **Figures fit their container** (`fit_width=True`, new on every figure
  function). A figure keeps its pixel composition (1100 px wide by default)
  and, where its container is narrower (a notebook pane, a side panel, a
  page), scales down as a whole, never up, so the metric cards and the end of
  the slider no longer scroll out of view. Hover, the slider, and the buttons
  map to the right places (Plotly follows CSS transforms), the figure's box on
  the page shrinks with it, and it re-measures when the container is resized.
  `fit_width=False` keeps the exact width; `responsive=True` still hands the
  size to Plotly instead. Renderers that run no figure scripts (JupyterLab's
  and VS Code's Plotly renderers) show the exact width
  (`mlektic.visualization.fit`; `layout.meta["mlektic_visual"]["fit_width"]`).
- **Two-input multiclass logistic figures open in the regions view**:
  `probability_view="auto"` (the new default) selects `"regions"` for
  two-input multiclass models and `"surfaces"` elsewhere;
  `probability_view="surfaces"` restores the 3D surfaces.
- **Logistic figures show the log-loss panel and metric cards**
  (`show_loss=True`), as linear figures always have; `show_loss=False` hides
  them.
- **One-input logistic figures mark the decision point `x*`** at every detail
  level; the horizontal threshold line itself still appears with academic or
  complete detail or a threshold other than 0.5.
- **Linear figures with three or more inputs show the diagnostics band**
  (coefficients, predicted against observed, residuals):
  `show_diagnostics="auto"` (the new default) adds it exactly when there are
  three or more inputs; `show_diagnostics=False` leaves it out.

### Added
- **`mlektic.corpus.analysis` (torch-free)**: architecture comparison
  (`diff_corpus`, `CorpusDiff`), repeated homogeneous sibling detection
  (`detect_repeated_groups`, `RepeatedBlockGroup`), analytical FLOPs/MACs and
  activation-memory estimates (`estimate_block_compute`,
  `estimate_corpus_compute`), and numerical health diagnostics
  (`diagnose_snapshot`, `HealthFinding`).
- **`MathCorpusDocument` quick-exploration methods**: `summary()`, `explain()`,
  `find()`, `diagnose()`, `repeated_groups()`, and `compute_budget()`.
- **Corpus viewer & export upgrades**: `Download .svg` graph export,
  `Fold ×N` repeated-block folding with Inspector layer picker, **FLOPs**,
  **Health**, and **Anomalies only** Tensor Ledger controls,
  `export_corpus_latex(..., standalone=True)`, offline
  `katex_dir=...` asset inlining in `render_corpus_html` /
  `export_corpus_html`, optional `verify_vjp=True` autograd sanity checks,
  expanded numeric substitutions (`LayerNorm`/`RMSNorm`/`BatchNorm*`,
  `Softmax`, `scaled_dot_product_attention`, losses), 3-pass bidirectional
  barycenter DAG layout, and 6 new registry definitions (`HuberLoss`,
  `CosineEmbeddingLoss`, `TripletMarginLoss`, `OneCycleLR`, `LinearLR`,
  `SequentialLR`).
- **Model-aware dispatch (`mlektic.suggest_views`, `mlektic.visualize`)**:
  inspect recommended views or route Scikit-learn estimators, Pipelines, and
  PyTorch `torch.nn.Module` instances directly to their primary visualizer
  without eagerly importing `torch`.
- **PyTorch Mathematical Corpus (`mlektic.corpus`)**: hierarchical block-graph IR
  (`MathGraph`, `MathBlock`, `MathSpec`) with lazy PyTorch imports, `DepthPolicy`
  granularity control, 125 built-in PyTorch mathematical definitions (modules,
  functional/tensor ops, losses, optimizers, schedulers), `math_scope` and
  `register_math_block` extensibility, multi-stage `MathObserver` /
  `snapshots_from_recorder` numerical photographs, LaTeX/Markdown/JSON exporters,
  and a standalone interactive KaTeX HTML codex viewer across all 8 Mlektic
  skins (`davinci` default, `Forward f(x)` ↔ `Backward ∇L` autograd flow,
  `Math View` / `Raw Ops` abstraction toggle, guided walkthrough, and
  clickable snapshot trajectory sparklines).
- Supervised lessons (`mlektic.api.lessons`): `visualize_regularization`
  (Ridge/Lasso/ElasticNet paths down to the estimator's alpha, with the
  penalty region touching the RSS contours for two inputs),
  `visualize_bias_variance` (training and validation error per polynomial
  degree), `visualize_threshold` (score histograms, ROC, precision–recall,
  and confusion matrix at one moving threshold), `visualize_tree` (a fitted
  tree cut at every depth with leaf impurity), `visualize_boosting`
  (`staged_predict` stage by stage), `visualize_knn` (regions and
  cross-validated accuracy as k grows), and `visualize_svm` (boundary,
  margins, and support vectors as C rises to the estimator's).
- More unsupervised lessons: `visualize_dbscan` (scikit-learn's expansion
  order, ending on the estimator's labels), `visualize_hierarchical` (a
  falling cut through the dendrogram), `visualize_tsne` (an exact t-SNE
  reimplementation, labelled as one), and `visualize_autoencoder` (latent
  codes and reconstruction error at every `TorchTrainingRecorder`
  checkpoint).
- The remaining lessons of the audit's section D:
  `visualize_calibration` (the reliability diagram bin by bin, with the
  running ECE), `visualize_gaussian_classifier` (LDA, QDA, or Gaussian naive
  Bayes refitted on a growing sample, with 1σ and 2σ class ellipses),
  `visualize_perceptron` (one-sample `partial_fit` updates, one frame per
  weight change), `visualize_svm_lift` (a kernel SVM's points and decision
  surface lifted to `f(x)` in 3D), `visualize_kmeans_selection` (elbow and
  silhouette for every k), `visualize_pca_reconstruction` (rows or images
  rebuilt from k components, next to the scree plot), and `visualize_umap`
  (a labelled UMAP reimplementation that needs no `umap-learn`).
- Unsupervised lessons on two input features, each ending at the fitted
  estimator's own result (`mlektic.visualization.unsupervised`):
  - `visualize_kmeans` replays Lloyd's algorithm from scikit-learn's seeding
    (k-means++, random, or the `init` array) as assignment and update frames,
    with Voronoi cells, centre paths, and the inertia after every half-step;
  - `visualize_pca` turns a direction from the second principal axis to the
    first, with every projection and its distance to the line, and plots the
    projected variance rising from `λ₂` to `λ₁`;
  - `visualize_gmm` replays scikit-learn's own EM one warm-started iteration
    at a time, with points by responsibility, 1σ/2σ ellipses for every
    `covariance_type`, and the mean log-likelihood.
  With `n_init=1` and an integer seed the K-Means and mixture replays
  reproduce the fit exactly; `layout.meta` records whether they reached it.
- `visualize_lr_descent` runs real gradient descent on the objective of a
  one-input `LinearRegression`, `Ridge`, or `RidgeCV` (the mean squared error,
  plus `(alpha/n)·θ₁²` for ridge) and animates the line in the data next to the
  path of `θ = (θ₀, θ₁)` over the level curves of `J`, with the exact minimiser
  `θ*` (the estimator's own solution) as a star. The step size defaults to
  `1/L` (largest Hessian eigenvalue); `scale_features=True` runs on the
  standardised input, where the level curves are circles; `batch_size` gives
  stochastic mini-batches; a step above `2/L` diverges and the figure says so.
  It is labelled as a simulation; `layout.meta["mlektic_descent"]` records the
  run (`mlektic.visualization.linear.descent`).
- ``visualize_lr(show_diagnostics=True)`` adds, for three or more inputs, a
  band of three animated panels below the equation and loss: the coefficients
  as bars (the ten largest ``|θ_j|`` beyond ten inputs), predicted against
  observed values with the identity line, and residuals against predictions.
  The composition above keeps its size. Linear histories carry a
  ``prediction_sample`` (up to 400 evenly spaced rows, every displayed state)
  evaluated in the coefficients' own space, so the fitted state equals
  ``predict``; ``layout.meta["mlektic_diagnostics"]`` records what is drawn.
  The default figure is unchanged.
- One-input binary ``visualize_logistic`` figures mark the decision point
  ``x*`` where the probability curve crosses the threshold: a dotted vertical
  line, a dot at ``(x*, τ)``, and a plain-text ``x* = value`` label that move
  with the curve, one per crossing (a polynomial model can cross twice). It is
  drawn with the rest of the decision layer: academic or complete detail, or a
  threshold other than 0.5; the default essential figure is unchanged. The
  crossing comes from the logit of the drawn curve, so it is exact for affine
  models, and ``layout.meta["mlektic_decision_point"]`` records the fitted
  values.
- ``visualize_logistic(probability_view="regions")`` shows two-input
  multiclass probabilities from above instead of as overlapping 3D surfaces:
  each class colours the inputs where it is the most probable, more strongly as
  its margin ``p̂_k − max_{j≠k} p̂_j`` grows, a line marks every decision
  boundary, and data points keep their class colour so misclassified points
  stand out. Equations, metrics, the loss panel, skins, and ``class_focus``
  work as in the surface view, which remains the default.
- A **Step** button on every animated figure: a click stops playback and
  shows the next frame (after the last, the first), with the slider following.
  Every figure shows one order: Play, Pause, then **Step**, which mirrors
  Play's label (``⏭  Step`` under ``▶  Play``). Right below Play it takes Play's
  font, height, and left edge; where both must share one row, a slightly
  smaller **Step** follows Pause. Where frames carry many equations (at least
  ``HEAVY_FRAME_TEX_CHARS`` LaTeX characters per frame, as in multiclass models
  with several classes and inputs) playback is slow, so **Step** keeps Play's
  size in every layout, without changing the order. The controls share one left edge just above the plot and never cover an
  annotation; figures that place Play beside their slider keep that place.
  The button uses Plotly's ``"skip"`` method and the fluid controller (version
  6) advances the frame; ``export_figure(fluid_playback=False)``,
  ``show_optimized(fluid_playback=False)``, and mimetype renderers leave it
  out. ``layout.meta["mlektic_visual"]["step_control"]`` records the decision
  (``mlektic.visualization.step_control``).
- Four geometric neural lessons, every value an exact forward pass or autograd
  computation with recorded parameters, in the course notation:
  ``visualize_nn_decision`` (decision surface as a combination of the last
  hidden units, with exact fold lines z_j = 0 for one hidden layer and the
  readout weights Theta^(L)); ``visualize_nn_representation`` (the input plane
  through every affine map and activation, ending where the boundary is a
  vertical line along the readout direction); ``visualize_nn_training_step``
  (forward pulses, per-sample loss l, delta^(l) travelling back, edge gradients
  delta_j a_i, and one gradient step); and ``visualize_nn_gradient_flow``
  (static per-layer log10 gradient-norm maps that compare up to four runs).
  ``visualize_nn`` routes them as ``view="decision"``, ``"representation"``,
  ``"training_step"``, and ``"gradient_flow"`` (new ``targets`` argument).
- ``visualize_nn_weights(style="hinton")`` draws recorded weight matrices and
  intercepts as Hinton diagrams on one global scale.
- ``visualize_nn_loss_landscape(show_contour=True)`` adds a synchronized top
  view of the same exact slice with the projected path on its level sets.
- ``compact_html_escapes`` in ``mlektic.api.optimize`` (used by
  ``export_figure`` and ``show_optimized``).
- Notebook cases ``LEARN-NN-DECISION``, ``LEARN-NN-REPRESENTATION``,
  ``LEARN-NN-TRAINING-STEP``, and ``LEARN-NN-GRADIENT-FLOW`` in
  ``learn_03_neural_networks``, and the theme matrix ``NN-GEOMETRY-THEMES`` in
  ``qa_08_neural_structures``; the course notation page describes the new views.
- API reference entries for the new functions, and ``tests/test_neural_geometry_figures.py``
  covering the exact values, routing, payload size, and skins of the new views.

### Changed
- **Corpus UX and offline fallback**: `display_corpus_html(..., height=760)`
  now wraps the viewer inside an isolated `<iframe srcdoc="...">` so styles and
  DOM IDs never leak into notebooks; `export_corpus_latex` escapes LaTeX
  text-mode metacharacters in titles and block headers; `resolve_corpus_theme`
  accepts Mlektic layout theme aliases (`classic`, `academic`, `classroom`,
  `compact`, `accessible`) and is validated eagerly in `build_math_corpus`,
  `capture_snapshot`, `snapshots_from_recorder`, and `MathObserver.to_document`;
  and the viewer displays a discreet offline notice banner when the KaTeX CDN
  is unavailable.
- **Sklearn lesson parity and validation**: unfitted estimators consistently
  raise `NotFittedError` via `check_fitted`; `visualize_perceptron` clones and
  fits the preprocessing prefix of an unfitted `Pipeline`; `visualize_knn`
  skips cross-validation cleanly when `k` exceeds the minimum fold training
  size; `visualize_regularization` accepts fitted `RidgeCV`, `LassoCV`, and
  `ElasticNetCV`; and `visualize_lr_descent` accepts per-feature affine 1D
  `Pipeline`s.
- **Consistent `feature_names` and neural API parity**: `feature_names` and
  DataFrame `.columns` propagate through `explain_lr_prediction`,
  `explain_logistic_prediction`, `visualize_lr_descent`, and 2D supervised and
  unsupervised lessons; lesson docstrings clarify that `density` is recorded in
  metadata; `visualize_nn(..., view="loss_landscape")` routes to
  `visualize_nn_loss_landscape`; `visualize_nn_representation` accepts
  `frame_duration` as an alias for `stage_duration`; and
  `mlektic.api.neural.__all__` now lists all public neural views.
- **Performance and payload optimizations**: `apply_effects` batches all effect
  insertions so `fig.frames` is rebuilt once instead of once per effect (~37%
  faster default 1D `visualize_lr`); `legend_layout.py` vectorizes segment
  densification, samples up to 40 representative frames, and deduplicates
  annotations before conversion; `raster_frames.py` emits minimal hidden
  shapes, compact `:.6g` path coordinates, and omits invariant defaults
  (11–37% smaller HTML on 2D raster lessons); and `show_optimized` uses an
  auto-height wrapper so `fit_width=True` leaves no blank vertical gap.
- ``visualize_nn_graph`` colours edges on a symmetric ``±M`` scale (``M`` is
  the largest ``|θ|`` over the displayed checkpoints) through
  ``sign(θ)·√(|θ|/M)``, so small early weights are no longer one neutral grey;
  the colourbar keeps the true values and samples the same mapping. The header
  is 50 px shorter (top margin 115 px), and with a loss or update panel the
  animation buttons share the slider's row. The metadata gains ``edge_scale``.
- ``visualize_nn_representation`` scales each axis of a projected stage
  (readout direction, principal axes) on its own, so a cloud that is long in
  one direction fills the panel instead of a thin strip; the view line says
  "axes scaled separately". The input plane and the affine image of the plane
  keep one factor. The decision boundary is drawn only inside the data's convex
  hull, grown 10 %, without fragments in empty grid corners.
- ``visualize_nn_loss_landscape(grid_size=None)`` is the new default: the slice
  uses the finest odd grid with ``grid² × samples × parameters ≤ 10⁹``, from
  23 (the former fixed value) to 41 points per side. An explicit ``grid_size``
  is kept; the metadata records ``grid_size`` and ``grid_mode``.
- Prediction explanations (``explain_lr_prediction``,
  ``explain_logistic_prediction``, ``explain_nn_prediction``) open on the
  Output stage, with every card filled, the prediction drawn, and the Output
  button marked active; they used to open with three empty cards. The stage
  buttons still walk Input, Substitution, and Output, and Reset clears the
  cards. The neural metadata's ``initial_stage`` is now ``"Output"``.
- One numeric precision per figure: metric and loss cards print ``dec``
  decimals like the equations (the loss card used six), prediction explanations
  keep trailing zeros (``-0.5540``, not ``-0.554`` beside ``-1.6961``; inputs
  print as ``0.5000``), neural prediction summary cards print ``dec`` decimals
  like the derivation (they used at most three), and the neural training line
  prints the loss with four decimals like its metrics.
- The loss panel's horizontal axis ticks states the slider labels
  (multiples of the slider's label stride) and the final state, at most nine,
  so both scales read the same numbers; they used to disagree (``1, 14, 24, 38`` against
  ``1, 7, 14, 21``). The stride Plotly measures in the browser corrects the
  Python estimate when they differ; ``layout.meta["mlektic_timeline"]`` names
  the axes (``mlektic.visualization.timeline``).
- Animated 2D surfaces (linear plane, binary and multiclass logistic) send only
  their ``z`` values in frames, as ``float32``; the constant grids and the data
  points stay on the base traces. A 60-frame multiclass surface figure fell
  from about 12 MB to 2 MB of JSON, and binary and linear 2D figures from about
  4 MB to under 1 MB. Rendered geometry is unchanged.
- ``dusk`` is now the default theme of every figure: ``visualize_lr``,
  ``visualize_logistic``, ``explain_lr_prediction``,
  ``explain_logistic_prediction``, and every neural figure paint with ``dusk``
  when ``theme`` is omitted, producing exactly the same figure as
  ``theme="dusk"``. Skins never change geometry, so every element keeps the
  classic position and size. Pass ``theme="classic"`` for the previous
  unskinned colours. The default lives in ``DEFAULT_THEME`` and is resolved by
  ``default_theme`` in ``mlektic.visualization.design``; tests that check the
  classic colour contract now request ``theme="classic"`` explicitly, and new
  tests check that an omitted theme equals ``theme="dusk"``.
- Neural figures now follow every skin: their dark-canvas encodings are
  translated to the skin background (neutral greys keep their relative place
  between background and text; on light skins such as ``editorial`` and
  ``davinci`` saturated hues are darkened to a readable lightness while keeping
  their meaning). Previously prediction cards, metric curves, and captions
  could disappear or become unreadable on light skins.
- Exported and notebook-optimized HTML writes Plotly's slash escape in its
  two-character form; base64 typed arrays shrink by about a third.
- The fluid playback controller (version 2) replots heatmap and contour
  frames, which a redraw-free animate leaves unchanged, and decodes base64
  typed arrays inside frames, which Plotly.js does not.
- Removed the unused ``format="lesson"`` prototype before release. The public
  formats are now ``dashboard``, ``compact``, and ``report``. Static linear and
  logistic prediction explanations apply their complete Output stage before
  controls are removed, avoiding empty high-dimensional panels.
- Separated descriptive input-axis labels from algebraic feature symbols.
  Polynomial equations now render canonical terms such as ``x_1``, ``x_1^2``,
  and ``x_1*x_2`` regardless of the length of ``feature_names``.
- Kept binary threshold ticks numeric and moved the short ``tau`` label inside
  the 1D/2D geometry, preventing it from colliding with probability-axis titles.
- Unified the mathematical notation of every figure with the course reference:
  zero-based class indices (``c_0, ..., c_{K-1}``) in multiclass explainers,
  ``r`` as the class summation index, ``Theta`` and bold ``theta_0`` for
  dense weights and biases (no ``W``/``b``), ``eta`` for the learning rate and
  ``gamma`` for the scheduler factor, ``ln``, hats on estimated probabilities,
  ``k-hat`` for the arg-max index, transposed row vectors, ``vec(Theta)`` for
  flattened weights, and no rounded ``-0.0000``.
- Classification loss is called "Log-loss" in binary and multiclass figures
  (previously also "Cross-entropy"); the multiclass F1 card and metric-history
  key is now "Macro F1"; neural metric titles read MSE, MAE, and R².
- Multiclass Play/Pause sit slightly higher; multiclass 1D/2D keep their height
  under ``size`` presets; tall multiclass N-D matrices (d >= 5) sit lower and
  one point smaller; loss legends moved off the end of the curve.
- ``attach_highlight`` no longer injects a page-wide button stylesheet; button
  colours travel with each figure (see Fixed).

### Fixed
- Plotly's scatter transition wiped a static contour or heatmap sharing a
  subplot with animated scatter traces; the shape conversion now covers
  every figure that draws a raster, and converted open markers stay outlines.
- Under Plotly's own playback (JupyterLab and VS Code, which run no figure
  scripts), two-input multiclass figures with the loss panel lost their
  regions and data points while playing: a frame that also moved scatter
  traces made Plotly redraw the regions subplot with those traces only. In
  linear and logistic figures whose frames update contours or heatmaps, the
  moving parts of the loss panel (progress line, current-state markers) are now
  layout shapes, so frames update only rasters and the layout, and these
  figures step without a transition, which a raster cannot use
  (`mlektic.visualization.raster_frames`;
  `layout.meta["mlektic_raster_frames"]`).
- ``explain_nn_prediction(size="compact")`` (or an explicit ``width``) with
  wide values: the derivation was clipped on the right and its rows overlapped,
  and the Input card's vector ran past the card. The explanation keeps its
  height under size presets; at a known width, exact substitution rows that do
  not fit the column give way to the vector form, card text shrinks (to 11 px
  at most), and the model formula moves right of the stage buttons when they
  would meet. The default size, which follows its container, is unchanged.
- The neural graph's Play/Pause/Step buttons sat on the input layer's
  dimension label when a loss or update panel was shown.
- The loss legend of linear figures with three or more inputs sat on the loss
  panel's tick labels; it now sits inside the panel's top-right corner, and
  the legend pass moves it if the curve reaches there.
- Incremental replay now follows the fitted estimator's real training length:
  it covers exactly ``n_iter_`` epochs, spreading checkpoints over the
  per-sample update sequence (contiguous ``partial_fit`` slices) instead of
  running one extra epoch per requested state. Previously ``steps=10`` on a
  23-epoch ``SGDRegressor`` jumped at the fitted endpoint and ``steps=100``
  over-trained so the loss rose at the endpoint. State 0 is now the
  documented zero initialization rather than a state already trained for one
  epoch. ``source_detail`` records the schedule.
- With ``smooth="ema"``, the displayed loss ends at the exact fitted-endpoint
  value instead of a lagged average (the card showed ``EMA MSE = 0.1855`` next
  to ``MSE = 0.1463``); ``loss_raw`` is unchanged.
- Neural sliders print their current value at the rail's right end and start
  a fixed pixel distance after Play/Pause, which no longer overlap it
  (``visualize_nn_decision``, ``visualize_nn_representation``,
  ``visualize_nn_training_step``, Hinton weights).
  ``visualize_nn_loss_landscape`` moves Play/Pause from the title band, where
  they covered the slice disclosure, to the slider row, and shortens its 3D
  axis titles so they are no longer clipped.
- Linear 1D/2D figures and linear prediction explanations label the response
  axis ``y`` (observed data) instead of ``ŷ``.
- ``visualize_nn_decision`` places the field colorbar in the gap between the
  two columns, where its labels no longer cover the hidden-unit titles, and
  wraps its explanation; ``visualize_nn_representation`` wraps its stage and
  view text. Both used to clip mid-word at the right edge.
- Logistic prediction explanations evaluate the score before the link:
  ``z = θ0 + … = value`` and then ``σ(z) = 1/(1+e^{-(value)}) = p̂``. The 2D
  substitution card is taller, so the sigmoid line no longer leaves it.
- Polynomial pipelines show one intercept: the constant ``1`` column of
  ``PolynomialFeatures`` joins ``θ0`` in every equation and explanation
  (an exact rewrite of the same score), and titles count only the non-constant
  features ("1 variable → 2 features", not "→ 3"). Histories, metadata, and the
  mathematical contract keep the full transformed space.
- Numeric equations follow the symbolic order: ``(θ0) + (θ1)x_1`` in simple
  and plane linear figures (previously ``(θ1)x_1 + (θ0)``). Substituted values
  keep the parenthesised convention without an explicit ``+`` inside the
  parentheses (multiclass printed ``(+10.5586)``) and never print ``-0.0000``.
- With scikit-learn 1.10, ``LogisticRegression`` no longer exposes ``penalty``
  and deprecates ``C`` in favour of ``alpha = 1/C``; the regularization panel
  reported "none" for the default L2 model. It now reads the penalty family
  from ``l1_ratio`` and the strength from ``alpha`` (or from ``C`` when it is
  set explicitly, which scikit-learn still honours).
- Four-input multiclass ``visualize_logistic`` figures without the loss panel
  show two terms per score before the omission mark, so the score row stays
  inside the canvas, and lift the formula rows so the probability stack clears
  the slider label.
- The class legend of one-input multiclass ``visualize_logistic`` figures sat
  inside the probability panel, where the curves sweep every position across
  the frames, so it covered them. It now sits outside, to the right of the
  panel and level with its top, in a right margin sized for its labels;
  semantic class labels (``show_class_labels=True``) go on their own line
  (``p(class 0)`` / ``group-0``) so the legend stays narrow.
- The metrics readout of the same figures (``Log-loss | Accuracy | Macro F1``)
  was one long line anchored past the probability panel; on canvases up to
  about 1000 px wide (``size="compact"``, ``size="notebook"``) it reached back
  over the end of the top formula row. It is now a block with one metric per
  line in the right column, above the class legend and left-aligned with it,
  and the right margin also fits its longest line.
- The fitted-model derivation reserves the real height of each aligned row:
  rows whose terms carry feature labels (underbraces) are about twice as tall
  as plain rows, and were counted as plain, so the line after a long
  derivation (``Log-loss``) ended against its last row (``= 2.2869``). That line
  now sits midway between the derivation and the regularization line.
- The multiclass prediction explainer centres the input vector in its Input
  panel when it fits there with room to spare (checked on the narrowest size
  preset); wide entries keep the left-aligned layout.
- The default theme, ``dusk``, no longer leaves a trail of earlier model states
  behind animated curves and lines: only the current model is drawn. Aurora,
  ember, lumen, and the other motion skins keep their trails.
- Legends no longer sit on the data or on the labels they share a plot with.
  Every built figure checks each legend placed inside a plot against every
  point and line it draws in every frame, the line shapes of that plot, and
  its annotations (metric cards, the threshold label), and moves the legend to
  the first free corner or edge midpoint, or else to free space inside the
  plot. Binary figures whose class 0 lay
  under the bottom-right legend, and the loss legend that covered the
  Log-loss/Accuracy/F1 cards of ``visualize_logistic(..., show_loss=True)``,
  now keep both readable. ``layout.meta["mlektic_visual"]["legend_placement"]``
  records each decision.
- The decision-threshold line (``threshold`` other than 0.5) is drawn in the
  theme's text colour; it was white and disappeared on ``editorial`` and
  ``davinci``.
- Fluid playback no longer stops when a frame's Plotly or MathJax promise never
  settles, which can happen in VS Code, where every notebook output shares one
  page: Play and the slider move on after a bounded wait. Equations typeset
  ahead of time are rendered off-screen, so they can never show up on the page.
  The controller is version 4, so a page with older outputs picks up the fix.
- ``visualize_logistic(..., threshold=t)`` with one input and ``t`` other than
  0.5 could stay frozen in a notebook: Play and the slider did nothing and the
  threshold label sat in the top-left corner. Plotly adds a figure's frames, and
  runs the fluid controller, only after every MathJax job of its first draw has
  finished, and the LaTeX label ``$\tau=t$`` was the figure's only equation
  not already typeset on the page, so it waited in MathJax's page-wide queue.
  The label is now plain text (``τ = t``) at the right edge of the plot (and
  beside the 3-D surface), so the threshold adds no MathJax work.
- Typesetting equations ahead of time (fluid controller version 5) never stands
  in front of another figure in MathJax's page-wide queue: it waits until the
  queue is empty, keeps at most one equation in it for the whole page, stops
  for good if MathJax does not answer within 8 s, never removes a node MathJax
  has not reached yet, and none of its queue callbacks can throw (an exception
  there suspends MathJax 2's queue for every figure on the page).
- Pipelines that expand features (for example ``PolynomialFeatures``) are
  written in their transformed features u = phi(x) in every linear and
  logistic view, as the course notation defines them. Two-input linear,
  binary, and multiclass views wrote ``theta_1 x_1 + theta_2 x_2`` with only
  the first coefficients (a 2x3 Theta for a five-feature model), and the 3-input
  linear, binary, and multiclass views and the one-input multiclass view
  raised errors. Curves and surfaces stay in the raw inputs (they already came
  from the estimator); equations now list every transformed term
  (``x_1^2``, ``x_1 x_2``), long sums keep their first and last terms around
  ``\cdots``, multiclass matrices are ``Theta in R^{D x K}``, and the N-D views
  run on u with each coordinate named. Incremental logistic replays record
  their transformed coefficients too.
- ``explain_lr_prediction`` and ``explain_logistic_prediction`` accept such
  pipelines. Input shows x and u = phi(x) with the transformed terms,
  Substitution writes theta_0 + sum theta_j u_j (and sigma or softmax for
  classification) with the fitted numbers, and the curve, surface, and decision
  boundaries come from the estimator over the raw inputs (a polynomial boundary
  can have several pieces). The substituted value is checked against
  ``predict``/``predict_proba`` before anything is drawn. Wider maps use the
  coefficient views on u. Previously both explainers raised a dimension error.
- The binary logistic prediction explainer with three or more inputs used the
  two-input surface view and silently dropped x_3, x_4, ... from the
  substitution of z. It now has a coefficient view in which every input enters
  z exactly.
- Prediction explainers now carry the figure stylesheet that keeps button
  colours, so their active stage button is readable in dark themes and skins
  (Plotly filled it near-white under a light label). Where the stylesheet
  cannot run, light-label themes drop Plotly's active-button fill.
- Notebook cases no longer pin ``theme='academic'`` or ``'classroom'`` (93
  cases written before ``dusk`` became the default), so they show the default
  theme; theme, skin, and accessibility cases keep their explicit themes.
- The equation-change colouring of skins kept a negative number's sign outside
  its colour when the number started a matrix row (after the row break), so the
  magnitude alone was compared and could be coloured as an increase.
- Default titles describe the fitted model instead of only counting input
  columns. A ``PolynomialFeatures(2) -> LinearRegression`` pipeline on one
  column was titled "Linear Regression (Simple, 1 variable)"; it is now
  "Polynomial Regression (degree 2, 1 variable → 2 features)". Titles name the
  polynomial degree, other non-affine preprocessing ("on Transformed
  Features"), the transformed dimension, the regularized family (Ridge, Lasso,
  Elastic-Net), and K for multiclass logistic models, in ``visualize_lr``,
  ``visualize_logistic``, and both prediction explainers. Affine scaling keeps
  the plain titles. A title longer than its canvas shrinks (to 14 px at
  least) and clears the Play/Pause buttons.
- Hover labels are readable in every theme and skin. Plotly filled each box
  with its trace colour, so a light data marker gave a light box with light
  text on dark skins, and a dark marker a dark box with dark text on light
  ones. Every label now uses one solid theme background (the skin background
  moved 10% toward its text colour) with the theme's text colour on top.
- The slider and Play/Pause no longer freeze on notebook pages that show
  several figures, such as VS Code or classic Jupyter. Each output loads its own
  copy of Plotly.js, and the copy that ``window.Plotly`` points to replaced the
  event emitters of a figure drawn by another copy the first time it redrew it.
  3-D frames, heatmaps and contours do that. Every listener was dropped, so the
  slider and Play stopped responding, and the slider no longer followed the
  animation. The fluid playback controller (version 3) now carries the
  listeners over to the new emitters and replays a slider move made in between.
- Figure buttons keep a readable label on hover in every theme. Their colours
  now come from a stylesheet scoped to each figure, carried with its HTML, so
  several themes can share a notebook page and exported files match notebooks.
- Binary Accuracy and F1 now use the displayed threshold; R² follows sklearn's
  constant-target convention; log-loss clipping matches sklearn in every view.
- Ridge, Lasso, and ElasticNet penalties are reported (elastic-net with
  `(1-rho)/2`); prediction explainers back-transform any verified per-feature
  scaler and refuse preprocessing they cannot write in original units.
- Neural binary metrics read logits vs probabilities from the criterion; the
  hyperparameter panel shows the update rule of the actual optimizer setup
  (SGD with or without momentum/Nesterov, Adam, AdamW; other optimizers are
  named rather than given Adam's rule), the class-weighted cross-entropy mean,
  and the ReduceLROnPlateau rule.
- Multiclass prediction explainers showed one-based class indices
  (``c_1`` for the first class); they now match ``classes_``.
- The weights view labels normalization scales as ``gamma`` and kernel tensors
  as flattened kernel entries; activation vectors are marked as batch means
  with their real dimension; the training loss is labelled "Recorded loss".
- Overlapping and clipped labels found by a visual review of all QA figures:
  multiclass formulas touching Play/Pause, N-D matrices touching the model
  formula, binary N-D expansions reaching the metric column, clipped
  backpropagation readouts, the neural graph key over the colour-bar title,
  and 3D tick numbers colliding with long feature names.
- Constant targets and constant neural metrics get readable axis ranges;
  short neural training curves use integer step ticks.
- Prediction-explainer text follows the skin colour in every stage.

### Added
- Added `course/notacion_matematica.html`, the Spanish course notation reference:
  every symbol the figures use, with its dimension and where it appears.
- Added ``threshold`` to ``fit_history_logistic`` and ``LogisticHistoryConfig``.
- Added the `dusk` (muted aurora), `chalkboard` (framed slate with smudges and
  a chalk typeface), `davinci` (old laid paper with foxing, sepia ink, red
  chalk, handwritten typeface), `ember` (fire, with residual segments that
  shrink as the model learns), and `lumen` (classic colours with ember's light
  and effects) skins. Skins may set a typeface (loaded with the figure, with
  system fallbacks); equations keep MathJax's font. Skins now shade 3D class
  surfaces and class-coloured points with their own palette, and textured
  backdrops (grain, mottling, smudges, laid lines, foxing, vignette) and an
  optional frame are available to skin definitions.
- Added the `aurora`, `editorial`, and `blueprint` themes. They are skins: they
  repaint a figure and keep the classic geometry, so no element moves. `aurora`
  adds a fading trail of earlier model states, a glow under the model line, a
  loss-progress marker, and equation numbers coloured by direction of change.
  Skins are defined as data in `mlektic/visualization/skins/definitions.py`.
- Added fluid playback for animated figures. Stepping the slider or playing no
  longer redraws the whole figure and re-typesets every equation: equations
  Plotly already rendered are replayed pixel-identically, equations of frames
  not shown yet are typeset while the page is idle, and Play keeps its configured
  ``frame_duration``. It is active in Colab, classic Jupyter, ``show_optimized``,
  and ``export_figure``; both helpers accept ``fluid_playback=False``.
- Added `visualize_nn_hyperparameters()` and `view="hyperparameters"`, an
  instance-based PyTorch contract that lists every detected effective module,
  optimizer-group, objective, and scheduler setting without row truncation,
  pairs each value with its mathematical role and definition, and marks
  execution-only switches as non-mathematical. The neural recorder can now
  retain optional scheduler configuration for later lessons.
- Added separate neural fitted-prediction stages for Input, Substitution,
  Output, and Reset; ``parameter_state="training_replay"`` preserves the
  historical checkpoint animation as an explicit, distinct mode.
- Added an optional synchronized recorded-loss panel to dense neural graph
  animations, including the selected loss name and explicitly non-evaluated
  hollow markers for perceptual interpolation frames.
- Added ``visualize_nn_loss_landscape()`` for exact batch-loss evaluation on a
  disclosed affine two-direction parameter slice with a projected recorded
  optimization trajectory; it never labels the slice as the full landscape.
- Added ``visualize_nn_backpropagation()`` and ``view="backpropagation"`` with
  dense-layer chain-rule equations, globally comparable recorded layer
  gradient norms, adjacent parameter-update norms, and current loss, while
  distinguishing gradient computation from optimizer updates.
- Added ``math_font_scale`` to neural public figures as an additive way to
  enlarge LaTeX annotations whose size does not change with Plotly viewport
  zoom.
- Added a versioned renderer-independent neural execution graph, dual FX/eager
  capture with explicit provenance, semantic descriptors, and native Plotly
  block rendering for branches, merges, shared calls, multi-I/O, embeddings,
  recurrent networks, attention, Transformers, and transparent generic blocks.
- Added public `inspect_nn()`, `visualize_nn_blocks()`, opt-in
  `architecture_mode="blocks"` / `view="blocks"`, and
  `register_neural_descriptor()` extension APIs while preserving the legacy
  architecture view as the default.
- Added neural recorder history schema version 2 with independent buffers,
  effective optimizer groups, optional optimizer-state norms, temporal phase
  declarations, and buffer-aware historical replay.
- Expanded the neural QA notebook with a complete large-network matrix covering
  architecture, execution blocks, dense graph, prediction substitution,
  performance, weights, activations, backpropagation, and loss geometry, in
  addition to the existing public Plotly routes, synthetic and real datasets,
  and complex graph structures.

- Added the Phase-5 English documentation architecture: introduction,
  installation, rigorous linear/logistic/neural lessons, mathematical
  conventions, animation/performance, themes/formats/sizes, prediction
  explanations, export, compatibility, limitations, gallery, and contributing
  guides.
- Added twelve deterministic, output-cleared notebooks: eight maintainer human
  visual-QA matrices and four focused student lessons. Their 98 stable case IDs
  cover all public dimensional routes plus meaningful estimator, data,
  preprocessing, provenance, motion, mathematical-density, prediction, theme,
  format, size, accessibility, and neural-training variants.
- Added a machine-readable documentation-to-notebook manifest and validator.
  Every new or materially changed public documentation page must add a new real
  figure cell to its corresponding QA notebook; assertion-free cells, unique
  IDs, explicit display, cleared outputs, and complete mappings are CI enforced.
- Added deterministic notebook generation/execution tools, a local exploratory
  notebook archive with SHA-256 inventory, contributor guidance, Python
  3.9-3.13 test CI, optional PyTorch validation, documentation/package checks,
  clean wheel import smoke testing, PR notebook smoke execution, and scheduled
  full visual-notebook execution.
- Added complete package metadata, optional notebook/docs development extras,
  project URLs, classifiers, keywords, license metadata, and public
  ``mlektic.__version__``.
- Added a dedicated model/hyperparameter visual matrix covering linear
  ``alpha``, penalties and learning rates; logistic ``C``, penalties and class
  weights; and neural binary, multiclass, regression, deep-dense, and
  convolutional configurations.
- Added the opt-in Phase-3 visual system across linear, logistic, prediction,
  and neural public figures: immutable `VisualTokens`, `classic`, `academic`,
  `classroom`, `compact`, and `accessible` themes; `dashboard`, `compact`, and
  `report` formats; named sizes; explicit dimensions;
  responsive scaling; and reduced-motion final-state rendering.
- Added schema-versioned `layout.meta["mlektic_visual"]` metadata containing
  every resolved visual choice, token, dimension, motion decision,
  accessibility declaration, and responsive export setting.
- Added non-color redundancy in the accessible theme, responsive HTML
  inheritance, a Phase-3 Sphinx guide, implementation record, and executable
  end-user showcase notebook.
- Added Phase-1 mathematical detail levels to `visualize_lr()` and `visualize_logistic()`: `detail="essential"` keeps the compact main visualization, while `"academic"` and `"complete"` add a stable fitted-model derivation without reducing animation frames or hybrid motion.
- Added estimator-backed `layout.meta["mlektic_math"]` contracts for linear, binary logistic, and multiclass logistic figures, including dimensions, feature space, parameters, one observation's contributions, reconstructed/model predictions, objective values, decisions, fitted class order, probability link, regularization settings, and canonical-versus-exact optimizer semantics.
- Added `show_objective`, `show_regularization`, `feature_names`, and `sample_index` controls to linear and logistic training figures; added binary `threshold` and multiclass `class_focus` controls to logistic figures.
- Added verified affine preprocessing conversion and transformed-feature mathematics for non-affine pipelines, using `get_feature_names_out` where available and explicitly declining to claim unavailable raw-space coefficients.
- Added a dedicated Sphinx mathematical-parity guide and an executable end-user Phase-1 notebook covering linear, binary, multiclass, pipeline, high-dimensional, and motion configurations.
- Added `show_class_labels=False` to logistic training and prediction figures. Indexed classes are the uncluttered default; fitted semantic labels can be revealed without removing their always-available metadata.
- Added `show_history_context=True` to linear and logistic public visualization APIs; setting it to `False` hides only the title subtitle while preserving slider and metadata context.
- Added a schema-versioned provenance contract for tabular histories, including replay/interpolation source detail, full and displayed checkpoint coordinates, estimator-reported iterations, smoothing/decimation settings, warnings, and final-state comparison.
- Added separate `loss_raw` and `loss_display` arrays while retaining `loss_hist` as a backward-compatible display alias.
- Added visible replay/interpolation subtitles and honest slider/loss-axis coordinates without changing classic geometry or animation defaults.
- Added strict validation for history configuration, training data, themes, prediction controls, supplied prediction/probability/class values, and unsupported explicit replay.
- Added extrapolation-aware linear and logistic prediction explanations, explicit counterfactual mode, string-label support, and auditable figure metadata.
- Added public `export_figure()` with explicit inline/CDN Plotly and MathJax dependency semantics.
- Added English-first history semantics, architecture, visualization, advanced-use, implementation-plan, and phase-0 verification documentation.
- Added hybrid 1D linear-regression animation with synchronized visual subframes for the model line, numeric coefficients, loss, and metrics; semantic checkpoints remain distinct in the slider and the symbolic definition stays in LaTeX.
- Added optional PyTorch support through `mlektic[torch]`, including `TorchTrainingRecorder` for frame-aligned loss, metrics, parameter values, gradients, compact activation vectors, and optimizer/loss metadata.
- Added a LaTeX-annotated architecture diagram with tensor dimensions, semantic layer shapes, formulas, configured hyperparameters, and compact summaries for large models.
- Added an animated mathematical network graph with one stable frame per training step, true global min/max scales for node outputs and edge weights by default, optional relative node contrast and forward-signal edge modes, simultaneous wine-red backpropagation overlays, final model tensors, and readable hover data without raw LaTeX syntax.
- Added a compact 2-by-2 learning-performance grid for loss and three independent metrics, automatic classification/regression metric inference from predictions and targets, and explicit empty metric panels when a history contains only loss.
- Added opt-in neural graph ``updates`` and ``hybrid`` evolution modes with
  signed parameter-update halos, previous-checkpoint or initial-state
  references, truthful global or explicit frame-normalized scales, top-k edge
  emphasis, update/gradient norm summaries, and smooth perceptual subframes
  that remain distinct from recorded optimizer checkpoints. The established
  absolute graph remains the default.
- Positioned neural update diagnostics in a dedicated band below the semantic
  timeline, with independent plotting coordinates so animated values remain
  legible without covering equations, nodes, edges, or color scales.
- Preserved neural activation heatmaps and mathematical color scales under
  additive themes, including ``accessible``; neural nodes are no longer
  restyled as generic data markers. The signal-color QA case now uses smooth
  perceptual subframes across every recorded checkpoint.
- Added a globally scaled forward-activity glow to every dense neural graph;
  signed color plus thickness and opacity encode
  ``s_ji = theta_ji * a_i`` independently of the opt-in parameter-update halo.
  The network band is vertically bounded so upper nodes cannot overlap its
  mathematical encoding legend.
- Added explicit dense-replay dropout disclosure: dropout remains visible in
  the semantic execution graph, while dense replay states that historical
  stochastic masks are not recorded and that activity glow is not a dropout
  encoding.

### Changed
- Replaced the obsolete README neural quick start with a complete recorder-v2
  workflow and current calls for architecture, graph replay, training,
  parameter evolution, fitted prediction, backpropagation, and effective
  hyperparameter mathematics. The guide now states capture timing, view
  separation, bounded-display semantics, and topology-routing guarantees.
- Separated neural training observation from fitted prediction completely:
  training replay now exposes only Play/Pause plus checkpoint navigation,
  parameter/signal equations, and no fixed-query/result cards or duplicated
  prediction; final prediction exposes only Input, numerical Substitution,
  Output, and Reset stages.
- Replaced the generic neural Substitution card with a fitted numerical
  substitution that multiplies actual query values by the corresponding fitted
  coefficients and reports the resulting first-unit pre-activation.
- Allocated neural forward equations by rendered line count and moved prediction
  controls to a reserved upper-left row, preventing multiline dense equations,
  activation formulas, and stage cards from overlapping.
- Replaced proportional neural forward-row spacing with an explicit MathJax
  baseline pitch and inter-layer corridor. Four-row Linear expansions now keep
  at least 0.08 paper coordinates before the following activation; replay uses
  its available upper band, and only genuinely dense layouts fall back from
  14-point to 13-point mathematics.
- Bounded any single expanded Linear derivation to four rendered rows; larger
  layers retain the exact computed vector but use the symbolic matrix form, so
  a deep lesson cannot consume the spacing reserved for subsequent layers.
- Increased the canonical large dense graph from five to eight sampled neurons
  per layer and made node diameter adapt to visible density, while retaining
  complete dimensions and sampled-count metadata.
- Split convolutional pedagogy explicitly between the complete execution-block
  topology and a bounded dense-classifier replay seeded by the actual first
  ``Linear`` input; the latter discloses omitted spatial modules in the figure
  and metadata.
- Preserved builder-reserved 12 px neural Play/Pause controls under every
  additive theme, including ``classroom``, instead of allowing theme typography
  to enlarge the buttons.
- Reduced the two overlaid neural loss-slice checkpoint labels from 17 px to
  15 px while preserving the surrounding title, axes, colorbar, and secondary
  explanatory typography.
- Increased spacing between graph activity/update legends, moved recorded
  objective headings safely inside their panels, and separated prediction
  controls from input and substitution headings.
- Made the per-edge recorded backpropagation overlay independently configurable
  through ``show_backpropagation`` and disabled it by default to reduce animated
  trace count. The neural QA gallery includes matched cases with and without it.
- Enlarged legacy neural architecture equations and hyperparameter labels,
  allocated parameter-evolution rows by rendered matrix height, increased the
  loss/update panel height, and labeled the final recorded loss directly on the
  three-dimensional loss slice without claiming convergence.
- Standardized neural graph header, colorbar, slider, and panel spacing;
  increased essential mathematical type; centered panel headings; and kept
  large-network readability through semantic/tensor truncation instead of
  shrinking all formulas.
- Redesigned the dedicated backpropagation animation with readable per-layer
  gradient, update, relative-update, loss, and loss-change values and slower
  default playback. Its lines remain redundant encodings, not the sole lesson.
- Reframed ``explain_nn_prediction()`` as an explicit Input / Substitution /
  Output view and added a winning-class result only when BCE or cross-entropy
  semantics justify it.
- Replaced the verbose middle summary in collapsed execution graphs with a
  compact visible operation count while retaining complete hover provenance.
- Moved learning-performance metric summaries farther above subplot titles and
  increased the upper margin.
- Rebalanced parameter-evolution typography and vertical spacing, replacing
  the disconnected floating vertical ellipsis with a plain-language count of
  omitted intermediate tensors.
- Moved neural parameter and forward-pass animation controls to a reserved upper-left area so buttons never cover the displayed equations.
- Fixed the mathematical-network parameter readout so weights and the training step update through animation traces without forcing a flickering redraw, and separated the title from the composed-function equation.
- Added explicit exact-zero and inactive-ReLU hover labels, inset the animated step readout, softened node outlines, and moved mathematical colorbar titles above their scales with wider outer margins.
- Added `explain_nn_prediction()` for time-aware layer-by-layer forward-pass mathematics, numerical substitutions for `z = Theta a + theta_0`, and summarized representations for deeper networks.
- Added standalone and notebook HTML mathematical reports with the complete taxonomy, definition, configuration, dimensions, parameter roles, and training evolution for every layer.
- Added reusable history metric builders for linear and logistic animations, including built-in support for `loss`, `mse`, `r2`, `mae`, `accuracy`, and `f1`, plus custom metric callables.
- Added reusable history sampling utilities to decimate long animation histories through `max_frames` or `frame_step`.
- Documented the adapter extension path for future model families, including non-Scikit-Learn estimators and upcoming neural-network visualization work.
- **2D Multiclass Logistic Regression Visualization**: Added full support for visualizing multi-class logistic regression in 2-dimensional feature spaces. The builder dynamically generates a 3D plot displaying the actual data points on the floor grid and $K$ distinct translucent, colored probability surfaces hovering and adjusting over time.
- Integrated a live LaTeX panel directly into the 2D multiclass layout, including the parameter matrix, bias vector, probability link, and step-by-step evaluation of representative class probabilities.
- Modified capture engines (`strategy_iterative.py` and `strategy_interp.py`) to systematically extract and cache a multidimensional probability surface history (`p_surfaces_hist`) required for $K$-class 3D rendering.
- Comprehensive `pytest` test suite covering `visualize_lr`, `visualize_logistic`, and `explain_lr_prediction` across 1D, 2D, and ND dimensional boundaries, including Pipeline scenarios.
- Moved legacy tests and old modules that were incompatible with Scikit-Learn to `old_mlektic_core`.
- Added an extreme complexity local test case (`local_test/log_test_2_var.py`) demonstrating `K=20` and `d=20` to validate robust mathematical rendering in maximum stress scenarios.
- `explain_lr_prediction()` and `explain_logistic_prediction()`: tools for mathematically and visually explaining predictions of already trained linear and logistic regression models.
- Dynamic metrics parameter (`metrics`) to display multiple variables (e.g., `loss`, `mse`, `r2`) simultaneously with smart number formatting to avoid visual overflows.
- Comprehensive initial documentation in `README.md`.
- Proper docstrings and enabled pydocstyle in ruff for Sphinx readiness.
- `frame_duration` control parameter to adjust animation speeds.
- Extensive local test cases matching notebook scenarios, including large multivariable tests (100 and 150 variables).

### Fixed
- Reserved a matrix-height row for bounded neural-weight omission notices, so
  the omitted-parameter count cannot cross either adjacent matrix in any
  animation frame. Crowded backpropagation readouts now alternate between two
  fixed rows, while omitted-layer scope disclosure occupies a separate lower
  caption below every gradient and update value.
- Replaced unbounded single-line configuration captions in legacy neural
  architecture figures with semantic multiline module columns. First and last
  captions anchor inward, classroom typography remains readable, and complete
  PyTorch configuration values remain available on hover.
- Rebuilt neural prediction staging around a fixed paper-coordinate section
  contract. The initial render is now Reset; Input, Substitution, and Output
  reveal cumulative fixed shapes whose borders are independent of asynchronous
  MathJax measurement. Summary vectors use at most two representative
  coordinates and three decimals, while the substitution preview uses a bounded
  three-row first-term / final-term / bias-and-result contract. Detailed vectors
  use a precision-aware width budget and aligned layer-owned formula blocks, so wide
  layers, deep networks, high decimal precision, themes, and public size
  presets cannot push equations outside their derivation column.
- Assigned neural graph content to invariant semantic rows for the model,
  parameter snapshot, training phase, optional backpropagation equation,
  heatmap legend, activity glow, update halo, and scope disclosure. Dynamic
  parameter/step traces use an invisible graph axis that spans every header
  row while node/edge content retains its bounded network domain. This keeps
  all graph variants aligned without placing the forward equation beside
  heatmap notation or clipping the evolving parameter snapshot when a loss
  panel is present.
- Reserved a 0.065 paper-coordinate clearance between the update-halo
  explanation and the uppermost node in every update-aware dense graph,
  including layouts with synchronized loss or diagnostics panels.
- Made neural loss-slice playback progressive: the initial state contains only
  its checkpoint marker, the projected path is revealed by frames, and the
  fixed 15 px final-loss annotation appears only at the recorded endpoint. The
  surface can no longer occlude or progressively shrink the final label, and a
  disclosed visual-only z-offset prevents WebGL from hiding the endpoint marker.
- Derived dense-graph node diameter from actual rendered vertical separation,
  leaving a real inter-node gap even when optional lower panels compress the
  graph. Numeric colorbar ticks now remain 11 px under every theme and size.
- Routed graph requests to the complete execution topology whenever dense
  replay would omit convolution, normalization, pooling, Dropout, tensor
  operations, shared calls, or branches. Execution formulas alternate above
  and below successive nodes, so CNN stages remain complete and their notation
  cannot collide.
- Kept all four neural performance plots visible with only the training
  Play/Pause controls and checkpoint slider exposed.
- Made mathematical-architecture node dimensions density-aware for collapsed
  deep networks and replaced free-floating arrow glyphs with boundary-aware
  connectors. Arrow shafts and heads now occupy only the corridor between
  modules and never enter their semantic shapes.
- Increased the rendered gap between tall neural weight matrices and their
  matching bias vectors, and moved dropout/CNN scope disclosures below the
  activity-glow definition rather than alongside it.
- Fixed the multi-head-attention equation separator so MathJax receives
  ``\quad head_i`` instead of the invalid raw command ``\quadhead_i``.
- Expanded the mathematical safety padding of neural Substitution and Output
  cards to 18 px and lowered the first layer in short prediction diagrams so
  MathJax remains inside its borders without crowding the Input vector.
- Fixed static neural prediction reports and reduced-motion alternatives so
  removing staged controls first selects the complete Output explanation
  instead of leaving an input-only figure under a three-stage title.
- Contained the complete neural prediction output inside its bordered card and
  reserved a separate lower row for the highlighted final prediction so it no
  longer collides with the last activation substitution.
- Lifted multi-row neural weight matrices above their matching bias vectors
  using pair-aware rendered spacing, preventing MathJax matrix descenders from
  crowding the bias notation without moving the remaining parameter rows.
- Separated neural execution-block equations from node captions with a
  pixel-stable offset, and moved formulas to hover for dense parallel columns
  where an inline layout cannot remain collision-free.
- Replaced raw LaTeX in neural block hover cards with readable Unicode/plain
  mathematics, wrapped long attention/configuration details, and restored all
  observed output shapes for eager multi-output modules.
- Added theme-aware high-contrast boxes and borders to plotted prediction-value
  annotations (`y_hat` and `p_hat`) in linear, binary-logistic, multiclass, 2D,
  and 3D prediction explainers so values remain legible over model geometry.
- Prevented compact figures with academic/complete derivations from compressing
  the plot domain until the lower mathematics panel overlapped slider labels;
  the panel reserve and upper equation/title clearance now remain stable across
  named size presets and animated frames.
- Suppressed the expected Scikit-learn convergence warning produced only by Mlektic's intentional one-iteration replay initialization; warnings from the user's own estimator fit remain untouched.
- Synchronized coefficient-bearing logistic interpolation so every intermediate score, sigmoid/Softmax/OvR probability, curve or surface, and empirical loss is derived from the same interpolated parameter state; probability-only fallbacks are explicitly labeled.
- Restored normal 15-point typography and an inline coordinate tuple for ordinary two-feature linear prediction results; only genuinely long formatted coordinates now trigger a compact 13-point wrapped layout.
- Kept binary prediction axes numeric for string-labeled estimators so fitted sigmoid curves and probability surfaces remain visible; the two-feature boundary is now the actual `p=0.5` intersection line, and results identify both fitted-class probabilities and the winning label.
- Separated the multiclass 2D coefficient matrix and bias vector so the bias is centered between the matrix and class-score equation.
- Prevented normalized-OvR probability substitutions from crossing into loss panels by using exact compact fractions only in constrained replay layouts.
- Recentered multiclass ellipses in 1D and nD, removed empty rows from compact nD input vectors, and honored `max_theta_cols` in dense multiclass matrices.
- Removed empty loss subplots from linear and binary-logistic nD figures when `show_loss=False`.
- Shortened replay/interpolation provenance subtitles while preserving N/K, estimator iterations, and explicit endpoint-origin semantics.
- Balanced the multiclass probability stack by lowering only the first expanded fraction, keeping the ellipsis visually centered, and sharing the same fraction spacing and typography across 1D, 2D, and nD figures.
- Increased vertical separation between the definition and substituted sigmoid equations in binary logistic 2D figures so fraction numerators do not overlap the equation above.
- Fixed temporal decimation labels so retained checkpoints keep their source coordinates instead of being renumbered `0..N-1`.
- Fixed smoothed loss figures so the visible Loss/Log-loss metric uses the same display series while raw empirical values remain unchanged.
- Fixed 1D and 2D prediction ranges so out-of-range queries remain visible and are identified as extrapolations.
- Stabilized Play/Pause styling during 3D redraw animations by keeping buttons white with black text in every interaction state, without JavaScript state tracking or changes to interpolation.
- Moved hybrid 1D metric cards into a dedicated vertical side column so longer values cannot overlap each other or the loss plot.
- Prevented 2D prediction substitutions and results from overflowing by using compact LaTeX scientific notation, smaller panel typography, and a wrapped output tuple.
- Replaced display-only multicolumn grids for high-dimensional inputs and parameters with mathematically faithful truncated column vectors in linear and multiclass-logistic prediction explanations.
- Restored high-contrast metric cards in hybrid 1D animations using synchronized marker-and-text traces, preserving smooth playback without layout redraws.
- Restored animated LaTeX parameter and metric updates in Jupyter for layout-driven views; simple 1D regression now avoids layout redraws through synchronized numeric traces.
- Limited EMA smoothing to loss histories so displayed parameters always remain mathematically consistent with model geometry and probabilities.
- Prevented 2D regression lines from appearing partially drawn or blinking during playback by preserving every SVG line point and ensuring Plotly transitions finish before the next animation frame begins.
- Fixed multiclass logistic mathematics so figures and prediction explanations detect Softmax versus normalized one-vs-rest sigmoids instead of always claiming Softmax.
- Corrected ND parameter dimensions, matrix orientation, scalar output spaces, generic class notation, and the separation between `Theta` and `theta_0` across linear and logistic views.
- Replaced repeated expanded OvR denominators with compact exact normalizers to prevent LaTeX substitutions from overflowing into adjacent plots.
- Kept neural animation button labels readable when Plotly applies its light hover state.
- Fixed root-package exports so `from mlektic import explain_lr_prediction` matches the documented public API.
- Fixed logistic metric histories so classification metrics map predictions back to the original class labels instead of assuming zero-based label indexes.
- Preserved scaler metadata in interpolation histories so pipeline visualizations can evaluate metrics in the requested display space.
- **Plotly Visual Overflows**: Resolved massive text layout overlaps in logistic regression `prediction` views (1D, 2D, Multiclass 1D, and Multiclass ND) by precisely tuning Grid `column_widths`, `row_heights`, and expanding bounding boxes beyond default axis constraints.
- **Result Output Alignment**: Forced strict left-alignment on `\max` and `\hat{y} = \text{argmax}` math equations inside Multiclass result panels to prevent right-drifting.
- **Y-Axis Stand-Offs**: Prevented the $p(y=k \mid x)$ axis label from crashing into mathematical panels by directly shrinking `title_standoff` instead of disturbing layout proportions.
- **Plotly HTML Animation Rendering**: fixed an issue where exported HTML animations had unstable lines that cut or lengthened due to dynamic array resizing. Arrays (`loss_hist` and `step_axis`) are now padded with `None` to maintain a constant length across all frames.
- **Multivariable Prediction Formatting**: in `explain_lr_prediction` for $d \ge 3$, the output coordinate display string now properly appends $\hat{y}$ at the end (e.g., $(x_1, \ldots, x_d, \hat{y})$) to ensure mathematical consistency with 1D and 2D views.
- Fixed baseline value logic in `test_1_var.py`.

### Changed
- Reorganized notebooks by audience under ``notebooks/learn``, ``notebooks/qa``,
  and ``notebooks/archive``. Earlier phase notebooks retain Git history; seven
  very large exploratory notebooks remain preserved locally and ignored rather
  than being deleted or committed with stale embedded output.
- Preserved every retained animation frame in the dashboard and compact
  formats. Only the explicit report and reduced-motion alternatives
  freeze the exact final displayed state and remove temporal controls.
- Made `density` a validated alias of the Phase-1 `detail` contract for tabular
  training figures while leaving `detail` authoritative when density is
  omitted.
- Honored `show_loss=True` for synthetic interpolation across linear and logistic dimensionalities. These curves are labeled as interpolation MSE/log-loss rather than optimizer training loss; synthetic paths retain raw endpoint-exact values, replay-only EMA is declared explicitly, and compact linear models up to 10 variables use a shorter, better-balanced canvas with a wider loss panel.
- Wrapped fitted-model contribution expansions into dynamically spaced LaTeX rows. Moderate-dimensional panels show every coefficient-value product; higher-dimensional panels show a bounded, contribution-ranked selection and disclose the omitted count separately while preserving every value in metadata.
- Clarified synthetic interpolation with its baseline-to-fitted parameter equation and documented that polynomial-feature linear models can form nonlinear original-space geometry without implying gradient-descent training.
- Closed incremental linear and logistic replays with an explicitly labeled `fitted` endpoint from the supplied estimator. Intermediate states remain reconstructed, while the final equations, geometry, probabilities, raw loss, and evaluation metrics now match the model exactly; metadata records every state origin and the endpoint policy.
- Standardized one-dimensional linear-regression playback across all mathematical detail levels: the interpolated fitted equation now evolves in a dedicated LaTeX band above the plotting axes, metric cards retain their organized side column, and the equation no longer covers observations or the fitted line. The equation remains a trace update, so hybrid subframes keep `redraw=False`; academic panels remain separate below the slider.
- Advanced history metadata to schema version 2 with explicit coefficient-space semantics and parameter-versus-probability interpolation targets.
- Clarified that incremental Scikit-learn histories are reconstructed replays over clones and that non-incremental paths are synthetic interpolations, not recovered optimizer histories.
- Changed Sphinx documentation language to English and made the new public contract English-first.
- Changed `show_optimized()` to import IPython lazily so the core package import does not require notebook dependencies.
- Documented the animation rendering contract: hybrid 1D linear views keep symbolic LaTeX fixed and animate synchronized numeric traces, native views redraw dynamic MathJax substitutions, and notebook-friendly hybrid cadence is typically 30-45 FPS.
- Unified learnable-parameter notation across linear, logistic, and neural models: vectors use `theta`, matrices use `Theta`, and bias vectors use `theta_0`.
- Added configurable 2D animation transitions while preserving redraws for Plotly 3D traces; existing `steps`, `max_frames`, and `frame_step` controls remain available for temporal sampling.
- Completed the README, Sphinx guides, architecture reference, and public neural API docstrings for the PyTorch workflow, exact global heatmaps, optional relative/signal modes, inferred metrics, exact ReLU zeros, animated parameter readouts, and notebook/standalone HTML reports.
- Refactored `HistoryEngine` so it orchestrates capture, metric building, temporal sampling, smoothing, and parameter scaling through smaller focused helpers.
- Tightened Ruff configuration to lint the maintained package, tests, and Sphinx configuration while excluding generated, legacy, and manual-test directories.
- Updated README and Sphinx documentation for metrics, frame controls, `multiclass_2d`, generated API reference, and future adapter scalability.
- Replaced broad replay-configuration handling in the Scikit-Learn adapter with explicit parameter attempts and narrower exception handling.
- **Surface Smoothing (2D)**: Drastically enhanced rendering quality for Logistic Regression 2D probability surfaces and decision boundary planes by boosting the mesh grid resolution.
- **Layout Dimensions**: Enforced fixed `height` (and dimensions when appropriate) across visualization frames to guarantee consistent aspect ratios and eliminate bounding jitters.
- Refactored rendering core files (`prediction.py`, `multivar.py`, `binary_nd.py`, `multiclass_1d.py`) to eliminate Plotly trace code duplication, dynamically assemble subplot columns, and centralize LaTeX builders for better maintainability.
- Improved formatting and alignment of LaTeX mathematical annotations in the multivariable logistic regression visualization (`multiclass_nd.py`).
- Adjusted the layout of the logistic regression visualization for multi-class and multi-variable configurations to prevent overlapping of equations and matrices.
- Refined Multiclass Logistic prediction (1D and ND): replaced static matrix prediction display with dynamic mathematical argmax equations in the Result panel.
- Tightened mathematical substitution bounds and probability annotation bounds for high-cardinality multi-class classification (e.g. K=30) to eliminate vertical canvas overflow.
- Separated probability equations into aligned individual blocks (`\begin{aligned}`) allowing distinct configurations without compromising perfect equality alignment.
- Modified Y-axis positioning for numerical fraction and definitions to use available vertical canvas space properly.
- Re-synced formatting logic for the 1-graph vs 2-graphs layouts to make annotations mathematically identical (`multiclass_1d.py`).
- Refactored `last_class_tail_latex` to maintain proportional positioning relative to numerical and symbolic definitions.
- Automatically open HTML in browser for animations 1 and 2 in single variable tests.
- Set Plotly renderer to `notebook` by default in tests.
