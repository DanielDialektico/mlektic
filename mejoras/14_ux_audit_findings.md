# User-perspective animation audit — findings and proposals

## Method

A user-style gallery of 32 public figures was generated with the installed
package (Python 3.11, scikit-learn 1.8, Plotly 6.5, PyTorch 2.13) and reviewed
in a browser: initial state, Play, Pause, final state, and the right-hand
panels. Covered cases:

- linear: 1D `SGDRegressor` replay, 1D `LinearRegression` interpolation,
  `detail="complete"`, `PolynomialFeatures(2)` pipeline, 2D scaled SGD
  pipeline, 6-feature `Ridge`, and three prediction explanations (1D, 2D,
  extrapolation);
- logistic: binary 1D (closed form and SGD), binary 2D academic, binary 6D,
  iris multiclass 1D, 2D, 4D, a scaled SGD multiclass 2D pipeline, and two
  prediction explanations;
- neural (XOR-like data, `Linear(2,8)-Tanh-Linear(8,1)`, Adam, 300 steps):
  architecture, graph, training, weights, Hinton, prediction, backpropagation,
  gradient flow, training step, decision, representation, loss landscape, and
  hyperparameters.

Every figure built without exceptions or warnings, most in under 2.5 seconds.
Fixes are verified by regression tests in `tests/test_ux_audit_fixes.py` and
`tests/test_api_neural.py`, and by re-rendering the affected figures.
The findings below are ordered by severity. Each one states the evidence and
the proposed action. Status is tracked in the last column of each table.

## A. Errors

| ID | Finding | Evidence | Action | Status |
|----|---------|----------|--------|--------|
| A1 | Incremental replay ignores the estimator's real number of epochs. `strategy_iterative` calls `partial_fit` `steps - 1` times regardless of `n_iter_` or early stopping. | `SGDRegressor(max_iter=200)` stopped at `n_iter_=23`. With `steps=10` the penultimate state is `w=2.06, MSE=0.273` and the fitted endpoint `w=2.24, MSE=0.146` (visible jump). With `steps=100` (the README example) the replay over-trains to `MSE=0.1446` and the loss **rises** to `0.1463` at the fitted endpoint. | Replay exactly `n_iter_` epochs when it is known. When more checkpoints are requested than epochs, split every epoch into contiguous mini-batches of `partial_fit`, which are genuine SGD updates; when fewer are requested, keep the full replay and let display sampling choose checkpoints. | Fixed |
| A2 | The first displayed replay state is already one epoch trained. | First state `w=0.82, b=0.33` for a target slope of 2.2. The student never sees the initial parameters. | Start the replay from the documented initial parameters (zero coefficients and intercept, the scikit-learn default for SGD without `coef_init`). | Fixed |
| A3 | The EMA loss card and curve contradict the exact endpoint. | At the fitted state the figure shows `EMA MSE = 0.185511` next to `MSE = 0.1463`; the plotted curve ends at the lagged value. | Keep `loss_raw` untouched, but pin the displayed series to the exact value at the fitted endpoint, which is not an optimizer update and must not be smoothed. Record the decision in smoothing metadata. | Fixed |
| A4 | Play/Pause overlap the subtitle in `visualize_nn_loss_landscape`. | Buttons are drawn over "Exact batch evaluation on an affine 2-D slice…". | Reserve vertical space for the controls below the subtitle. | Fixed |
| A5 | The Pause button overlaps the slider label in neural figures with a slider (`decision`, `representation`, `training_step`). | Rendered text reads "PauseRecorded step: 5", "PauseStage: x", "Pausestart". | Shift the slider (and its label) to the right of the transport controls. | Fixed |
| A6 | Colorbar tick labels overlap subplot titles in `visualize_nn_decision`. | "11.81", "5.91", "0.00" are drawn over the `a_3^{(1)}` and `a_5^{(1)}` titles. | Move the colorbar into the gutter, or reserve its width in the domain. Done: the left column ends at 0.39 and the colorbar sits at 0.405, before the right column starts. | Fixed |
| A7 | Long explanatory text is clipped on the right in `decision` and `representation`. | Ends with "…combine the folds into" and "…the boundary is a vertical li". | Wrap explanatory text to the figure width. Done with `wrap_html`, which wraps by visible characters and never splits a tag. | Fixed |
| A8 | Multiclass ND equations overflow to the right and the last fraction collides with the slider label. | `d=4`, `K=3` iris figure. | Abbreviate expanded softmax terms earlier or shrink the font as `d` grows. Done: without the loss panel the score row shows two terms per class before `⋯`, and the formula rows move up so the probability stack clears the slider label. | Fixed |
| A9 | Logistic prediction explanation: the substituted `σ(z)` overflows its box and the numeric value of `z` is never shown. | 2D binary explanation, Output stage. | Add the evaluated `z = …` line and give the substitution card enough height. Done: `z = … = value`, then `σ(z) = 1/(1+e^{-(value)}) = p̂`. | Fixed |
| A10 | The observed-data axis of linear 1D/2D figures is labeled `ŷ`. | Data points (observed `y`) are plotted on that axis. | Label the response axis `y`; the model is identified by the legend and equation. | Fixed |
| A11 | Polynomial equations show a redundant bias column. | `ŷ = θ₀ + θ₁·1 + θ₂x₁ + θ₃x₁²`; the title reports "1 variable → 3 features". | Fold the constant feature into the intercept for display and report the non-constant features. Metadata keeps the full transformed space. Done in animated figures, prediction explanations and titles. | Fixed |
| A12 | Numeric equations reverse the symbolic order and print awkward signs. | Symbolic `θ₀ + θ₁x₁` vs numeric `(0.8236)x₁ + (0.3298)`; `+(-0.0667)`, `(+10.5586)`. | Render numeric equations in the symbolic order. Decision: keep the library's parenthesised substitution convention (`+ (−0.0667)`), which shows each coefficient exactly as substituted and lets skins colour every number with its own sign. Fixed: symbolic order in simple and plane linear figures, no explicit `+` inside parentheses, and no `-0.0000`. | Fixed |

## B. Visual and experience improvements

| ID | Finding | Action |
|----|---------|--------|
| B1 | Default figures are 1100 px wide with `responsive=False`; in an 800 px pane the metric cards and slider handle are scrolled out of view. | Consider a versioned default change to container-aware sizing (the classic contract currently forbids silent changes). **Done (approved default change):** `fit_width=True` on every figure function: a figure wider than its container scales down as a whole with a CSS transform, never up, keeping its pixel layout; its box on the page shrinks with it, Plotly maps hover and clicks through the transform, and a `ResizeObserver` re-fits it. `fit_width=False` keeps the exact width. Mimetype renderers, which run no figure scripts, keep the exact width. |
| B2 | Multiclass 2D uses three opaque probability surfaces that hide each other and the data. | Default to a 2D top view: argmax regions colored by class, opacity proportional to `max p̂`, decision boundaries, and class-colored points; keep 3D as an option. **Done as opt-in** `probability_view="regions"` (opacity follows the margin over the runner-up); making it the default needs an approved versioned change, since the classic default is preserved. **Now the default** (`probability_view="auto"` selects regions for two-input multiclass models). Making it the default exposed a playback bug under Plotly's own player: frames that also moved the loss panel's scatter traces made Plotly redraw the regions subplot without its contours and points; the moving loss parts are now layout shapes in such figures. |
| B3 | Binary logistic 1D has no loss curve or metric cards, unlike linear 1D, and does not mark the decision point `x*` where `p = 0.5`. | Add the log-loss panel, metric cards, and an animated `x*` marker with the threshold line. **Done:** the loss panel and metric cards already existed behind `show_loss=True` (off by default, unlike linear; turning it on by default needs an approved versioned change; **now on by default**, and the `x*` marker is drawn at every detail level). The animated `x*` marker (dotted line, dot, and label per crossing, exact for affine models) is drawn with the threshold line, at academic/complete detail or a threshold other than 0.5, so the classic essential figure is unchanged. |
| B4 | Linear ND shows only the equation and the loss curve; half the canvas is empty. | Add animated coefficient bars, predicted-vs-observed, and residual panels. **Done as opt-in** `visualize_lr(show_diagnostics=True)`: a band below the composition (which keeps its pixel size; compressing it made the pixel-sized equations collide), with the ten largest coefficients beyond ten inputs and up to 400 sampled rows from the history's new `prediction_sample`. Making it the default needs an approved versioned change. **Now the default** for three or more inputs (`show_diagnostics="auto"`). |
| B5 | Prediction explanations open with three empty cards until a stage button is pressed. | Start populated (Output stage) or show all stages initially. **Done:** linear, logistic and neural explanations open on the Output stage with the Output button active; the buttons still walk the stages and Reset clears the cards. |
| B6 | Control order differs between figures (Play/Pause/Step, Step/Play/Pause, Step above). | One shared control layout. **Done:** one order everywhere, Play, Pause, then Step (under Play, or after Pause in one row), with Step mirroring Play's label; heavy multiclass frames keep Step at Play's size instead of putting it first. Where the controls sit (top margin, or beside a bottom slider) still follows each builder. |
| B7 | Decimal precision differs inside a figure (`4.424866` next to `4.4249`). | One precision policy driven by `dec`. **Done:** metric and loss cards use `dec` (the loss used six), explanations keep trailing zeros (`-0.5540`, inputs `0.5000`), neural prediction summary cards use `dec` like their derivation, and the neural training line prints loss and metrics with four decimals. Neural figures without a `dec` argument keep their own single formats (`L=` with six significant digits in the landscape and backpropagation views). |
| B8 | Loss-axis ticks (1, 14, 24, 38…) do not match slider ticks (1, 7, 14, 21…). | Share tick positions. **Done:** the loss axis ticks multiples of the slider's label stride and the final state (at most nine), so every other axis tick is a slider label; Python estimates the stride and the figure's script corrects it with the value Plotly measured. Neural training figures, whose loss axis counts recorded steps, are not covered. |
| B9 | `visualize_nn_graph` leaves a large empty band above the network; early edges are uniformly grey. | Compact the header; use a symmetric, per-frame-readable edge scale. **Done:** the top margin is 115 px instead of 165 (the figure is 50 px shorter); edges use a symmetric ±M scale (M = largest \|θ\| over the displayed checkpoints) coloured by sign(θ)·√(\|θ\|/M), so a weight at a tenth of M keeps about a third of its colour, and the colourbar is sampled from the same mapping (true values, gradient steep near zero). With a loss or update panel the Play/Pause/Step buttons used to sit on the `a^{(0)}` label; they now share the slider's row, left of it. |
| B10 | `visualize_nn_representation` compresses the `a^{(1)}` stage into a thin vertical strip; the white boundary contour has stray fragments at grid edges. | Rescale each projected stage independently; mask the contour outside the data hull. **Done:** projections (readout direction, principal axes) scale each axis on its own and say so in the view line ("axes scaled separately"); the input plane, exact coordinates and the isometric affine image keep one factor. Boundary points outside the data's convex hull, grown 10 % about the mean, are dropped. |
| B11 | The loss landscape surface is coarse and its 3D axis titles are clipped. | Increase grid resolution adaptively; axis titles shortened to `u (direction 1)` / `v (direction 2)` (done with A4). **Done:** `grid_size=None` (the new default) picks the finest odd grid with grid² × samples × parameters ≤ 10⁹, between 23 (the former fixed value, so large models cost what they did) and 41; an explicit `grid_size` is kept, and the metadata records `grid_size` and `grid_mode`. Frames carry only the path, so the export grows only by the finer surface. |
| B12 | In linear figures with three or more inputs the loss legend sat on the loss panel's tick labels. | **Done:** the legend sits inside the loss panel's top-right corner and the legend pass moves it off the curve. |
| B13 | `size="compact"` neural prediction explanations with three inputs and values above 100: the Input card's vector runs past the card's left edge, and the derivation is clipped on the right and overlaps the layer labels (with three or four decimals alike). | Fit the card and derivation text to the compact width. **Done:** the explanation keeps its height under size presets (its rows sit at fixed paper heights, and the 0.84 compact scale packed them into each other); when the width is known (a preset or `width=`), exact substitution rows wider than the derivation column give way to the vector form, card text shrinks to as little as 11 px to stay in its frame, and the model formula moves right of the stage buttons when they would meet. The default size, which follows its container, is unchanged. |

## C. Performance

| ID | Finding | Action |
|----|---------|--------|
| C1 | Multiclass 2D exports are about 10 MB and play at ~145 ms per frame when 80 ms is requested (8.6 s instead of 4.8 s for 60 frames). | Every frame repeats the constant `x` and `y` grids of every surface, serialized as JSON lists instead of binary arrays. Send only `z` in frames, use NumPy arrays so Plotly encodes them in binary, and store float32. Expected reduction: more than two thirds. The same applies to binary 2D and linear 2D (~3.4 MB each). **Done:** 12.2 → 2.1 MB (multiclass), 3.9 → 0.7 MB (binary), 4.0 → 0.9 MB (plane). Frame time improved less (about 139 → 127 ms; 112 ms in the regions view): each frame also re-typesets its equations, which now dominates. **Measured again with the fluid controller at 80 ms requested:** the regions view, now the multiclass default, plays at 82.6 ms per frame (83.2 ms from an immediate play), on target. 3D surfaces still take about 136 ms: the WebGL replot of every surface (`Plotly.update` in the GL path) is the floor, so they stay opt-in. |

## D. Proposed additions

**Status:** every addition below is implemented; see
`codeasdoc/supervised_lessons.rst`, `codeasdoc/unsupervised_lesson.rst`, the
linear lesson's gradient-descent section, and `learn_06`/`learn_07`. The
calibration curve is its own lesson (`visualize_calibration`) rather than a
fifth panel of the threshold figure, which already has four. UMAP is a
labelled reimplementation, like t-SNE, and needs no `umap-learn`; its right
panel tracks neighbour preservation, because negative sampling does not
descend the exact cross-entropy.

### Supervised learning

1. **Simulated gradient descent for closed-form estimators.** Today a
   `LinearRegression` animation is a synthetic `α: 0 → 1` interpolation, which
   does not show learning. Run true gradient descent on the same objective
   (configurable learning rate and batch size), labeled as simulated, and
   pair it with a **loss contour in `(θ₀, θ₁)` with the trajectory**. A loss
   slice exists for neural networks but not for the most teachable case.
2. **Regularization paths** for Ridge, Lasso, and ElasticNet, with the
   constraint geometry (L1 diamond, L2 circle) touching MSE contours.
3. **Bias–variance lesson**: polynomial degree slider with train and
   validation error curves.
4. **Threshold lesson**: a threshold slider synchronized with ROC/PR curves,
   confusion matrix, and a calibration curve.
5. **Trees and boosting**: recursive partitioning with split impurity;
   `staged_predict` gives genuinely recorded history for gradient boosting and
   AdaBoost, matching the provenance philosophy.
6. SVM (margin, support vectors, kernel lift to 3D), KNN (k slider, Voronoi
   cells), LDA/QDA/Naive Bayes (Gaussian ellipses), and Perceptron
   (`partial_fit`).

### Unsupervised learning

1. **K-Means**: Lloyd iterations (assignment and centroid update), Voronoi
   cells, inertia curve, elbow and silhouette. History is reproducible by
   stepping `max_iter=1` from the previous centers.
2. **Gaussian mixtures / EM**: evolving covariance ellipses, responsibilities
   as blended colors, log-likelihood. `warm_start=True` with `max_iter=1`
   gives genuine EM history.
3. **PCA**: animated rotation to principal axes, projection, scree plot, and
   reconstruction with `k` components.
4. **DBSCAN** (growing ε-neighborhoods with core, border, and noise points)
   and **hierarchical clustering** (dendrogram synchronized with merges).
5. **t-SNE/UMAP** optimization frames, labeled as a reimplementation because
   scikit-learn does not expose intermediate embeddings.
6. **Autoencoders** in PyTorch, reusing `TorchTrainingRecorder`: latent-space
   and reconstruction evolution.

Recommended order: A1–A5 and B2 first; then the simulated-GD loss contour for
linear regression; then K-Means, PCA, and GMM, whose real history
scikit-learn allows recording.
