=========
Changelog
=========

Unreleased — neural execution-graph foundation
===============================================

Changed defaults
----------------

These defaults change what an unmodified call draws; each one is turned back
off with one argument:

- figures fit their container: a figure wider than its container scales down
  as a whole, never up, keeping its pixel layout, with hover, slider and
  buttons still aligned (``fit_width=True``, new on every figure function;
  ``fit_width=False`` keeps the exact width; see :doc:`themes_formats_sizes`);
- two-input multiclass logistic figures open in the regions view
  (``probability_view="auto"``; ``"surfaces"`` restores the 3D surfaces);
- logistic figures show the log-loss panel and metric cards
  (``show_loss=True``, as in linear figures);
- one-input logistic figures mark the decision point ``x*`` at every detail
  level;
- linear figures with three or more inputs show the diagnostics band
  (``show_diagnostics="auto"``; ``False`` leaves it out).

Added
-----

- **``mlektic.corpus`` analysis, folding, diagnostics, and offline export**:
  ``diff_corpus``, ``detect_repeated_groups`` (``Fold ×N`` in the viewer),
  ``estimate_corpus_compute`` (FLOPs/MACs/bytes), ``diagnose_snapshot``
  (health alerts + **Anomalies only** filter), ``MathCorpusDocument``
  helpers (``summary``, ``explain``, ``find``, ``diagnose``), ``verify_vjp``,
  expanded numeric substitutions, ``HuberLoss``/``CosineEmbeddingLoss``/
  ``TripletMarginLoss`` and ``OneCycleLR``/``LinearLR``/``SequentialLR``,
  bidirectional barycenter DAG layout, ``Download .svg``,
  ``export_corpus_latex(..., standalone=True)``, and ``katex_dir`` offline
  inlining (see :doc:`torch_corpus`);
- **Model-aware dispatch (``mlektic.suggest_views``, ``mlektic.visualize``)**:
  discover recommended views or route Scikit-learn estimators, Pipelines, and
  PyTorch ``torch.nn.Module`` instances directly without eagerly importing
  ``torch`` (see :doc:`getting_started` and :doc:`api_reference`);
- **PyTorch Mathematical Corpus (``mlektic.corpus``)**: hierarchical
  block-graph intermediate representation (``MathGraph``, ``MathBlock``,
  ``MathSpec``) with PyTorch-free core import, :class:`~mlektic.corpus.DepthPolicy`
  granularity control, 125 built-in mathematical definitions, ``math_scope`` and
  ``register_math_block`` extensibility, multi-stage ``MathObserver`` and
  ``snapshots_from_recorder`` numerical photographs, LaTeX/Markdown/JSON
  exporters, and a standalone interactive HTML/KaTeX codex viewer across all 8
  skins (``davinci`` default, ``Forward f(x)`` / ``Backward ∇L`` autograd
  flow, ``Math View`` / ``Raw Ops`` toggle, guided walkthrough, and snapshot
  trajectory sparklines; see :doc:`torch_corpus`);
- supervised lessons: ``visualize_regularization``,
  ``visualize_bias_variance``, ``visualize_threshold``, ``visualize_tree``,
  ``visualize_boosting``, ``visualize_knn``, and ``visualize_svm`` (see
  :doc:`supervised_lessons`);
- unsupervised lessons ``visualize_dbscan``, ``visualize_hierarchical``,
  ``visualize_tsne`` (an exact reimplementation, labelled as one), and
  ``visualize_autoencoder`` (see :doc:`unsupervised_lesson`);
- ``visualize_calibration``, ``visualize_gaussian_classifier``,
  ``visualize_perceptron``, and ``visualize_svm_lift`` (see
  :doc:`supervised_lessons`); ``visualize_kmeans_selection``,
  ``visualize_pca_reconstruction``, and ``visualize_umap``, a labelled UMAP
  reimplementation (see :doc:`unsupervised_lesson`);
- unsupervised lessons on two input features: ``visualize_kmeans`` (Lloyd's
  assignment and update steps with Voronoi cells and inertia),
  ``visualize_pca`` (a direction turning to the largest projected variance),
  and ``visualize_gmm`` (scikit-learn's own EM with 1σ/2σ ellipses and the
  log-likelihood), each ending at the estimator's result (see
  :doc:`unsupervised_lesson`);
- ``visualize_lr_descent``: simulated gradient descent on a one-input linear
  model's objective, with the line in the data and the path of
  :math:`(\theta_0,\theta_1)` over the level curves of :math:`J`, ending at the
  estimator's own minimiser (see :doc:`linear_lesson`);
- ``visualize_lr(show_diagnostics=True)``: for three or more inputs, animated
  coefficient bars, predicted-vs-observed, and residual panels below the
  equation, drawn from a new ``prediction_sample`` in linear histories (see
  :doc:`linear_lesson` and :doc:`history_semantics`);
- one-input binary logistic figures mark the decision point ``x*`` where the
  probability curve crosses the threshold, moving with the curve, whenever the
  threshold is drawn (academic or complete detail, or a threshold other than
  0.5); it is exact for affine models (see :doc:`logistic_lesson`);
- ``visualize_logistic(probability_view="regions")``, a top view of two-input
  multiclass probabilities: each class colours the inputs where it is the most
  probable, more strongly as its margin grows, a line marks every decision
  boundary, and data points keep their class colour; equations, metrics, the
  loss panel, skins, and ``class_focus`` work as in the surface view, which
  remains the default (see :doc:`logistic_lesson`);
- a **Step** button on every animated figure that shows one frame at a
  time, always after Play and Pause: right below Play in Play's own style and
  size, or after Pause when only one row fits; where frames carry many
  equations (multiclass models) it keeps Play's size in every layout. It needs
  the fluid
  controller, so exports without it and mimetype renderers leave it out (see
  :doc:`animation_performance`);
- four geometric neural lessons whose values are exact forward passes or
  autograd computations with the recorded parameters, in the course notation:
  ``visualize_nn_decision`` (decision surface built from the last hidden units
  and the readout weights, with exact fold lines for one hidden layer),
  ``visualize_nn_representation`` (the input plane through every affine map
  and activation), ``visualize_nn_training_step`` (one example through
  forward, loss, backpropagated deltas, edge gradients, and one step), and
  ``visualize_nn_gradient_flow`` (per-layer gradient-norm maps comparing up to
  four runs); ``visualize_nn`` routes them as ``view="decision"``,
  ``"representation"``, ``"training_step"``, and ``"gradient_flow"`` with a new
  ``targets`` argument (see :doc:`neural_lesson`);
- ``visualize_nn_weights(style="hinton")`` for Hinton diagrams of recorded
  weight matrices and intercepts on one global scale;
- ``visualize_nn_loss_landscape(show_contour=True)``, a synchronized top view of
  the same exact slice with the projected path;
- ``compact_html_escapes`` in ``mlektic.api.optimize``, used by
  ``export_figure`` and ``show_optimized`` to shorten embedded payloads;
- eight presentation skins that repaint a figure while keeping the classic
  geometry: ``aurora``, ``dusk``, ``ember``, ``lumen``, ``editorial``,
  ``blueprint``, ``chalkboard``, and ``davinci``. Motion skins add a trail of
  earlier model states, a glow, a loss-progress marker, and direction-coloured
  equation numbers; ``ember`` and ``lumen`` also draw residual segments that
  shrink as the model learns; some skins set a typeface while equations keep
  MathJax's font (see :doc:`themes_formats_sizes`);
- ``course/notacion_matematica.html``, the Spanish course notation reference
  that matches every figure (see :doc:`mathematical_conventions`);
- ``threshold`` on ``fit_history_logistic`` so metric histories use the drawn
  decision threshold;
- fluid playback for animated figures: stepping and playing replay already
  rendered equations instead of redrawing the figure and re-typesetting every
  equation, with pixel-identical output (``fluid_playback`` on
  ``show_optimized`` and ``export_figure``);
- ``visualize_nn_hyperparameters`` and ``view="hyperparameters"`` now expose
  every detected effective module, optimizer-group, objective, and scheduler
  setting with its value, mathematical role, and PyTorch-aligned definition;
  the recorder can retain optional scheduler configuration for this lesson;
- a versioned renderer-independent neural graph with typed nodes, port-aware
  tensor edges, parameter/buffer specifications, provenance, warnings, and
  serializable metadata;
- automatic ``torch.fx`` capture with truthful eager-hook fallback, preserving
  supported branches, merges, shared calls, multiple inputs/outputs, and integer
  embedding inputs;
- an extensible semantic descriptor registry for common dense, convolutional,
  normalization, embedding, recurrent, attention, Transformer, pooling,
  reshape, reduction, activation, and merge operations;
- opt-in native Plotly block figures and public ``inspect_nn``,
  ``visualize_nn_blocks``, and ``register_neural_descriptor`` APIs;
- neural recorder history schema version 2 with buffer snapshots, effective
  optimizer groups, optional optimizer-state norms, and explicit temporal
  capture/observation phases;
- a dedicated execution-graph guide, implementation record, automated coverage,
  human visual-QA matrix, and student architecture lesson.
- an exhaustive 42-case neural QA gallery covering every public Plotly figure,
  synthetic classification/regression, real Iris and breast-cancer tabular
  data, a real handwritten-digit CNN, and simple-to-complex graph structures.
- opt-in ``updates`` and ``hybrid`` neural evolution modes with signed update
  halos, global or explicitly frame-normalized scales, previous/initial
  references, update diagnostics, top-k emphasis, and perceptual subframes
  that never masquerade as optimizer steps.

Fixed
-----

- under Plotly's own playback (JupyterLab, VS Code), two-input multiclass
  figures with the loss panel no longer lose their regions and data points
  while playing: in figures whose frames update contours or heatmaps, the
  moving parts of the loss panel are layout shapes, and frames step without a
  transition;
- compact neural explanations fit their width: the derivation keeps its
  height, rows too wide for the column use the vector form, and card text
  shrinks to stay in its frame (see :doc:`neural_execution_graphs`);
- the neural graph's buttons no longer sit on the input layer's label when a
  bottom panel is shown;
- the loss legend of linear figures with three or more inputs no longer sits
  on the loss panel's tick labels: it sits inside the panel's top-right corner;
- incremental replay covers exactly the fitted estimator's ``n_iter_`` epochs,
  spreading checkpoints over the per-sample update sequence, and state 0 is the
  documented zero initialization; it used to jump or over-train at the fitted
  endpoint (see :doc:`history_semantics`);
- with ``smooth="ema"`` the displayed loss ends at the exact fitted-endpoint
  value instead of a lagged average; ``loss_raw`` is unchanged;
- neural sliders no longer overlap Play/Pause, and
  ``visualize_nn_loss_landscape`` moves its controls off the slice disclosure
  and shortens its 3D axis titles;
- linear figures and explanations label the response axis ``y`` (observed
  data) instead of ``ŷ``;
- ``visualize_nn_decision`` places its colorbar between the two columns, and
  neural decision and representation text wraps instead of clipping mid-word;
- logistic prediction explanations evaluate the score before the sigmoid, and
  the 2D substitution card keeps the sigmoid line inside it;
- polynomial pipelines show one intercept (the constant ``1`` column joins
  :math:`\theta_0`), and titles count only non-constant features;
- numeric equations follow the symbolic order ``(θ0) + (θ1)x_1`` and never
  print ``(+value)`` or ``-0.0000``;
- with scikit-learn 1.10, ``LogisticRegression`` regularization is read from
  ``l1_ratio`` and ``alpha`` (or an explicitly set ``C``) instead of being
  reported as "none";
- four-input multiclass figures without the loss panel keep the score row
  inside the canvas and clear the slider label;
- the class legend of one-input multiclass figures sits outside the
  probability panel, to its right and level with its top, instead of covering
  the curves;
- their metrics readout is a block with one metric per line above that
  legend, instead of a long line that covered the end of the top formula on
  compact and notebook canvases;
- the fitted-model derivation reserves the real height of rows with feature
  labels, so the line after a long derivation (``Log-loss``) no longer ends
  against its last row;
- the multiclass prediction explainer centres its input vector when it fits;
- the default theme, ``dusk``, no longer leaves a trail of earlier model states
  behind animated curves and lines; the other motion skins keep theirs;
- legends no longer sit on the data or on the labels beside them: each legend
  placed inside a plot is checked against every point and line it draws in
  every frame, the plot's line shapes, and its annotations (metric cards, the
  threshold label), and moves to the first free corner or edge midpoint, or to
  free space inside the plot; ``layout.meta["mlektic_visual"]["legend_placement"]``
  records the decision (see :doc:`visual_design`);
- the decision-threshold line is drawn in the theme's text colour; it was
  white and invisible on ``editorial`` and ``davinci``;
- fluid playback no longer stops when a frame's Plotly or MathJax promise never
  settles (possible in VS Code, where notebook outputs share one page); Play
  and the slider move on after a bounded wait, equations typeset ahead of time
  render off-screen, and the controller is version 4;
- a one-input ``visualize_logistic`` with a threshold other than 0.5 no longer
  stays frozen in notebooks with its threshold label in the top-left corner:
  the label is plain text (``τ = t``), so the figure's frames and controller no
  longer wait for MathJax's page-wide queue;
- typesetting equations ahead of time (controller version 5) only uses
  MathJax's page-wide queue when it is empty, keeps at most one equation in it,
  stops if MathJax does not answer, and cannot suspend the queue for the other
  figures on the page;
- pipelines that expand features (for example ``PolynomialFeatures``) are
  written in their transformed features :math:`\mathbf u=\phi(\mathbf x)` in
  every linear and logistic view: every transformed term appears, multiclass
  matrices are :math:`\Theta\in\mathbb R^{D_\phi\times K}`, and N-D views
  run on :math:`\mathbf u`; views that dropped coefficients or raised errors
  for two or three inputs are fixed (see :doc:`mathematical_parity`);
- ``explain_lr_prediction`` and ``explain_logistic_prediction`` accept such
  pipelines: Input shows :math:`\mathbf x` and :math:`\mathbf u`, Substitution
  uses the transformed terms, and the substituted value is checked against
  ``predict``/``predict_proba`` before drawing (see :doc:`prediction_explanations`);
- the binary logistic explainer with three or more inputs no longer drops
  :math:`x_3, x_4, \dots` from the substitution of :math:`z`;
- the active stage button of prediction explainers is readable in dark themes
  and skins;
- notebook cases no longer pin ``theme='academic'`` or ``'classroom'``, so they
  show the default theme;
- skin equation colouring keeps a negative number's sign at the start of a
  matrix row;
- default titles describe the fitted model (polynomial degree, transformed
  dimension, regularized family, number of classes), for example
  "Polynomial Regression (degree 2, 1 variable → 2 features)", and long titles
  shrink to clear the Play/Pause buttons;
- hover labels use one solid theme background with the theme's text colour in
  every theme and skin, instead of each trace's colour;
- the slider and Play/Pause no longer freeze on notebook pages with several
  figures (VS Code, classic Jupyter): when the last loaded copy of Plotly.js
  redrew a 3-D, heatmap, or contour frame of a figure drawn by another copy, it
  replaced the figure's event emitters and dropped every listener; the fluid
  playback controller (version 3) carries them over (see
  :doc:`animation_performance`);
- mathematical review: binary Accuracy/F1 follow the displayed threshold; R²
  uses sklearn's constant-target convention; log-loss clipping matches sklearn;
  Ridge/Lasso/ElasticNet penalties are reported with the correct elastic-net
  ``(1-rho)/2``; prediction explainers back-transform verified per-feature
  scalers and refuse other preprocessing; multiclass explainers use zero-based
  class indices; neural metrics read logits vs probabilities from the
  criterion; optimizer and scheduler rules follow the actual configuration;
- figure buttons keep a readable label on hover in every theme, with colours
  scoped to each figure;
- overlapping, clipped, and crowded labels found by a visual review of every
  QA figure, plus readable ranges for constant targets and metrics;
- bounded neural-weight omission notices now own a matrix-height row instead
  of floating over the next parameter tensor; crowded backpropagation values
  alternate across two fixed rows and place omitted-layer scope in a separate
  lower caption;
- legacy neural architecture configuration captions now wrap within semantic
  module columns, anchor inward at both canvas edges, and retain the complete
  detected PyTorch settings on hover.
- inline neural block equations now use a pixel-stable band below node labels;
  dense parallel columns move formulas to hover with an explicit notice instead
  of allowing labels, nodes, and equations to overlap.
- neural block hover cards now use readable Unicode/plain-text mathematics
  instead of exposing LaTeX commands in a Plotly surface that cannot render
  MathJax; eager multi-output nodes also report every observed output shape.

Changed
-------

- **Corpus UX & offline notice**: ``display_corpus_html(..., height=760)``
  isolates the viewer in an ``<iframe srcdoc="...">``; ``export_corpus_latex``
  escapes LaTeX text metacharacters in headings; ``resolve_corpus_theme``
  accepts Mlektic layout aliases (``classic``, ``academic``, ``classroom``,
  ``compact``, ``accessible``) and is validated eagerly across builders; and
  the viewer displays an offline banner when KaTeX CDN is unavailable (see
  :doc:`torch_corpus`);
- **Lesson parity, ``feature_names``, and neural routing**: consistent
  ``NotFittedError`` checks on unfitted estimators, unfitted ``Pipeline``
  support in ``visualize_perceptron``, fold-safe CV in ``visualize_knn``,
  ``RidgeCV``/``LassoCV``/``ElasticNetCV`` in ``visualize_regularization``,
  affine 1D ``Pipeline`` support in ``visualize_lr_descent``, ``feature_names``
  and DataFrame column propagation across explainers and 2D lessons,
  ``visualize_nn(..., view="loss_landscape")``, and ``frame_duration`` alias
  in ``visualize_nn_representation``;
- **Performance and payload optimizations**: single-pass frame rebuilding in
  ``apply_effects``, vectorized/sampled ``legend_layout``, compacted
  ``raster_frames`` shapes, and auto-height wrapper in ``show_optimized``.
- the neural graph colours edges on a symmetric ``±M`` scale through
  ``sign(θ)·√(|θ|/M)``, so small early weights keep their colour, with a
  colourbar sampled from the same mapping; its header is 50 px shorter, and
  with a bottom panel the buttons share the slider's row
  (see :doc:`neural_execution_graphs`);
- the representation view scales each axis of a projected stage on its own
  and draws the decision boundary only inside the grown data hull
  (see :doc:`neural_lesson`);
- the loss slice picks its grid from the cost of one loss evaluation, 23 to
  41 points per side, when ``grid_size`` is left at its new default ``None``
  (see :doc:`neural_lesson`);
- prediction explanations open on the Output stage, with every card filled
  and the prediction drawn; the stage buttons still walk the stages and Reset
  clears the cards (see :doc:`prediction_explanations`);
- one numeric precision per figure: metric and loss cards, prediction
  explanations (trailing zeros kept), and neural prediction summary cards print
  ``dec`` decimals, and the neural training line prints its loss with four
  decimals like its metrics (see :doc:`mathematical_conventions`);
- the loss panel's horizontal axis ticks state the slider labels, plus the
  final state, so both scales read the same numbers (see :doc:`animation_performance`);
- animated 2D surfaces (linear plane, binary and multiclass logistic) send
  only their ``z`` values in frames, as ``float32``; a 60-frame multiclass
  surface figure fell from about 12 MB to 2 MB of JSON, with unchanged
  geometry (see :doc:`animation_performance`);
- ``dusk`` is the default theme of every figure: linear, logistic, prediction,
  and neural figures paint with ``dusk`` when ``theme`` is omitted, exactly as
  with ``theme="dusk"``; geometry is unchanged, and ``theme="classic"`` keeps
  the previous unskinned colours (``DEFAULT_THEME`` and ``default_theme`` in
  ``mlektic.visualization.design``);
- neural figures follow every skin: their dark-canvas encodings are translated
  to the skin background, and on light skins saturated hues are darkened to a
  readable lightness, so prediction cards, metric curves, and captions no
  longer disappear on ``editorial`` or ``davinci``;
- exported and notebook-optimized HTML writes Plotly's slash escape in its
  two-character JSON form; base64 typed arrays shrink by about a third;
- the fluid playback controller (version 2) replots heatmap and contour frames
  and decodes base64 typed arrays inside frames (see
  :doc:`animation_performance`);
- one notation across figures, docs, and the course reference: ``Theta`` and
  bold ``theta_0``, ``eta`` for the learning rate, ``ln``, ``k``-hat for the
  arg-max index, "Log-loss" for classification loss, and "Macro F1" in
  multiclass;
- the README neural quick start now uses the recorder-v2 history contract and
  current public APIs for structure, replay, training, prediction,
  backpropagation, parameter tensors, and effective hyperparameters; it also
  explains temporal capture semantics and presentation-only bounds.

Compatibility
-------------

The established neural architecture figure remains the default. The block view
is opt-in, and current animation cadence, classic styling, dimensions, and
legacy history keys remain available.

Unreleased — phase 5 documentation and release readiness
=========================================================

Added
-----

- a complete English guide architecture covering installation, first lessons,
  mathematical conventions, motion, visual options, predictions, export,
  compatibility, limitations, gallery, and contribution policy;
- eight deterministic human visual-QA notebooks and four student notebooks with
  98 stable real-figure cases and cleared committed output;
- an enforced documentation-to-notebook manifest: new public documentation must
  add a corresponding assertion-free human inspection cell;
- notebook generation, validation, and non-mutating execution scripts;
- Python 3.9–3.13, PyTorch, docs, package, clean-import, notebook-smoke, and
  scheduled full-notebook CI workflows;
- complete package metadata and public version discovery.
- a dedicated estimator-hyperparameter guide and visual matrix spanning
  regularization, learning rates, weighting, neural topology, task, and loss.

Changed
-------

- earlier phase notebooks now live in the versioned archive, while the original
  large exploratory notebooks remain locally preserved with a tracked checksum
  inventory instead of bloating the release repository.
- postponed evaluation of Scikit-learn adapter type annotations preserves the
  documented Python 3.9 import contract without changing runtime behavior;
- strict Sphinx builds now start from a fresh environment and write to an
  ignored build directory, preventing committed artifacts from affecting CI.

Fixed
-----

- Python 3.9 test collection no longer fails while evaluating the
  ``np.ndarray | None`` return annotation;
- the compatibility guide no longer contains a duplicated fragment that Sphinx
  reports as unexpected indentation.

Compatibility
-------------

No visualization default changed. Classic dashboard styling, current sizes,
fluid animation, history semantics, and public figure behavior remain intact.

Unreleased — phase 3 visual design
==================================

Added
-----

- opt-in academic, classroom, compact, and accessible themes backed by public
  immutable design tokens;
- dashboard, compact, and report compositions;
- named sizes, explicit dimensions, responsive scaling, reduced-motion output,
  and responsive export inheritance;
- ``layout.meta["mlektic_visual"]`` audit metadata across tabular, prediction,
  and neural public figures;
- non-color marker and line redundancy for accessible views;
- a dedicated :doc:`visual_design` guide and Phase 3 showcase notebook.

Compatibility
-------------

Classic remains the default. Dashboard and compact formats preserve every
retained frame and the existing animation cadence. Only explicit report and
reduced-motion choices freeze the exact final displayed state.

Unreleased — phase 1 mathematical parity
=========================================

Added
-----

- opt-in ``academic`` and ``complete`` mathematical detail for linear and
  logistic training figures while ``essential`` keeps the compact main view;
- versioned ``layout.meta["mlektic_math"]`` contracts with estimator-backed
  dimensions, feature spaces, contributions, predictions, probabilities,
  objectives, decisions, class order, and regularization settings;
- ``show_objective``, ``show_regularization``, ``feature_names``, and
  ``sample_index`` controls;
- binary ``threshold`` and multiclass ``class_focus`` controls;
- verified affine preprocessing conversion and explicit transformed-feature
  mathematics for non-affine pipelines;
- a dedicated :doc:`mathematical_parity` guide and Phase-1 implementation
  record.

Changed
-------

- ``show_loss=True`` now displays empirical MSE or log-loss along synthetic
  interpolation instead of silently removing the curve; labels explicitly
  reject optimizer-loss claims, interpolation endpoints remain exact, and
  compact low-dimensional nD linear layouts use their space more efficiently;
- fitted-model contribution products now wrap into dynamically spaced LaTeX
  rows; moderate-dimensional models show every term, while larger models use a
  disclosed contribution-ranked selection and retain the complete vector in
  metadata;
- synthetic interpolation now has an explicit baseline-to-fitted parameter
  equation, and polynomial-feature documentation distinguishes linearity in
  fitted coefficients from nonlinear geometry in the original input;
- incremental linear and logistic sequences now end at an explicitly labeled
  exact fitted endpoint; prior states remain reconstructed replay and metadata
  preserves every state origin;
- coefficient-bearing logistic interpolation now derives every intermediate
  probability, geometry, and empirical loss from the same parameter state;
- one-dimensional linear figures now place the interpolated fitted equation in
  a dedicated LaTeX band at every detail level, outside the data axes and
  synchronized as a redraw-free trace;
- history metadata schema version 2 records coefficient space and whether
  logistic interpolation targets parameters or probabilities.

Compatibility
-------------

The essential default retains compact styling, controls, frame counts, and
motion. Its evolving one-dimensional equation now uses the shared LaTeX math
band instead of covering the data region. Academic panels are separate
fitted-model references and remain fixed during playback so hybrid trace-only
animation stays fluid.

Unreleased — phase 0 integrity contract
=======================================

Added
-----

- ``show_class_labels=False`` for indexed-by-default logistic figures with
  optional fitted semantic labels and persistent class metadata;
- schema-versioned provenance and timeline metadata for tabular histories;
- explicit ``replayed`` and ``interpolated`` sources;
- full and displayed checkpoint coordinates;
- interpolation alpha values;
- raw/display loss separation;
- visible source and N/K timeline labels;
- verified prediction values, counterfactual opt-in, and extrapolation labels;
- public ``export_figure`` helper with explicit Plotly/MathJax dependencies;
- English history-semantics and implementation documentation;
- phase 0 contract tests.

Changed
-------

- invalid history enum values and unknown metrics now fail early;
- explicit iterative mode requires ``partial_fit``;
- unknown themes no longer silently fall back to classic;
- the loss metric uses the same display series as the visible loss curve;
- logistic prediction formulas support string labels;
- binary prediction views expose fitted class order and keep string-labeled
  probability axes numeric so model curves and surfaces remain visible;
- the two-feature binary decision boundary is the actual 0.5 intersection line,
  and the output identifies both probabilities and the winning fitted label;
- query ranges expand to keep 1D/2D extrapolations visible;
- constrained multiclass replay layouts use exact compact probability fractions
  so equations remain inside the mathematical panel;
- multiclass matrix, bias, score, and probability blocks use stable independent
  spacing across 1D, 2D, and nD routes;
- nD figures omit the loss subplot entirely when loss is not displayed;
- ``show_optimized`` documentation is English and IPython is imported lazily.

Compatibility
-------------

Classic colors, fixed dimensions, trace geometry, and animation behavior remain
the defaults. ``loss_hist`` remains available as an alias of
``loss_display``. New subtitles and slider labels are intentional transparency
changes. Previously ignored invalid values may now raise actionable exceptions.

Known limitations
-----------------

- tabular replay remains reconstructed even though its separately labeled
  endpoint is the exact fitted estimator;
- a fully offline MathJax bundle is not supplied;
- responsive scaling is implemented; structural reflow requires choosing a
  dedicated compact or report format;
- full objective/regularization introspection belongs to the next phase.

Earlier development history
===========================

Earlier versions established linear 1D/2D/nD visualization, binary and
multiclass logistic visualization, Scikit-learn pipeline support, iterative and
interpolation strategies, metric histories, temporal decimation, hybrid linear
motion, and the PyTorch architecture/training/mathematical report family.

The repository-level ``CHANGELOG.md`` retains the detailed historical record.
Future entries should remain English-first and distinguish source semantics.
