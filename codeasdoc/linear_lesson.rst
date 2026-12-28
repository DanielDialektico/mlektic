First rigorous linear-regression lesson
============================================================

For a fitted model with ``d`` features, Mlektic uses

.. math::

   \hat y = \theta_0 + \mathbf{x}^{\mathsf T}\boldsymbol\theta.

The numerical equation shown above the geometry evolves with the displayed
state. The academic panel below the slider is deliberately separate: it derives
one prediction from the exact fitted model and reports empirical MSE, MAE, and
:math:`R^2`.

.. code-block:: python

   fig = visualize_lr(
       model,
       X,
       y,
       steps=30,
       max_frames=10,
       detail="complete",
       feature_names=["study_hours"],
       sample_index=12,
   )

Three or more inputs
====================

With ``d > 2`` there is no surface to draw, so the figure shows the evolving
equation and the loss and, below them, a band of three panels animated with the
same states (``show_diagnostics="auto"``, the default; ``False`` leaves the band
out):

- the coefficients :math:`\theta_j` as bars, in the units of the displayed
  coefficients (original, scaled, or transformed features); with more than ten
  inputs, the ten largest :math:`|\theta_j|` of the last state;
- the predicted :math:`\hat y_i` against the observed :math:`y_i`, with the
  identity line :math:`\hat y=y`;
- the residuals :math:`y_i-\hat y_i` against :math:`\hat y_i`, around zero.

.. code-block:: python

   visualize_lr(model, X, y)                          # with the band
   visualize_lr(model, X, y, show_diagnostics=False)  # equation and loss only

The predictions come from the history's ``prediction_sample`` and match the
estimator's ``predict`` at the fitted state. Above 400 rows the panels draw 400
evenly spaced rows, and their titles say so; metrics and loss still use every
row. ``fig.layout.meta["mlektic_diagnostics"]`` records the drawn coefficients
and the sample size.

Gradient descent on the same objective
======================================

``LinearRegression`` and ``Ridge`` solve their objective in closed form, so
they have no learning trajectory to replay. ``visualize_lr_descent`` runs
gradient descent on the same objective, for one input,

.. math::

   J(\theta)=\frac1n\sum_{i=1}^n\left(y_i-\theta_0-\theta_1x_i\right)^2
   +\frac{\alpha}{n}\theta_1^2,
   \qquad
   \theta^{(t+1)}=\theta^{(t)}-\eta\,\nabla J\bigl(\theta^{(t)}\bigr),

with :math:`\alpha=0` for ``LinearRegression`` (scikit-learn's ``Ridge``
minimises :math:`n` times this :math:`J`, which has the same minimiser). The
left panel moves the line through the data; the right panel draws the path of
:math:`\theta=(\theta_0,\theta_1)` over the level curves of :math:`J`, with the
exact minimiser :math:`\theta^\ast` from the normal equations as a star: it is
the estimator's own solution.

.. code-block:: python

   from mlektic import visualize_lr_descent

   visualize_lr_descent(model, X, y)                       # eta = 1/L, every row
   visualize_lr_descent(model, X, y, scale_features=True)  # z = (x - mean) / std
   visualize_lr_descent(model, X, y, batch_size=8)         # mini-batches
   visualize_lr_descent(model, X, y, learning_rate=0.05)   # too large: diverges

``visualize_lr_descent`` also accepts per-feature affine one-input pipelines
(for example ``make_pipeline(StandardScaler(), Ridge(alpha=2.0))``), running
descent in the transformed coordinate where the final estimator minimized its
objective while keeping original units on the data axis. Pass
``feature_names=["study_hours"]`` (or a DataFrame) to label the input axis.

- **Step size.** By default :math:`\eta=1/L`, where :math:`L` is the largest
  eigenvalue of the Hessian of :math:`J`: the largest step that never
  overshoots along the steepest direction. Steps above :math:`2/L` diverge;
  the run then stops and the subtitle says so.
- **Feature scale.** With a raw input far from zero the level curves are long,
  thin ellipses and descent crawls along the valley. ``scale_features=True``
  runs on the standardised input :math:`z=(x-\bar x)/s`; the Hessian becomes
  :math:`2I`, the level curves circles, and :math:`\eta=1/L` reaches
  :math:`\theta^\ast` in one step. The data panel keeps the original units.
- **Mini-batches.** ``batch_size`` estimates the gradient from that many rows
  per step (reshuffled each pass, seeded by ``random_state``), so the path
  zigzags around the descent direction.

The level curves are equally spaced values of :math:`\sqrt{J-J^\ast}`, so
equally spaced curves are equally spaced ellipses. When the two parameter
ranges are comparable the axes share one scale, and the path crosses every
level curve at a right angle. ``fig.layout.meta["mlektic_descent"]`` records
the step size, :math:`L`, every displayed iteration, the final distance to
:math:`\theta^\ast`, and whether the run diverged.

What is exact?
==============

The supplied estimator's final coefficients, fitted prediction, and endpoint
metrics are exact. Earlier Scikit-learn states are either reconstructed replay
checkpoints or synthetic interpolation states, as the subtitle and slider say.
``Interpolation MSE`` evaluates the dataset along the declared parameter path;
it is not a private optimizer-loss trace.

For an affine ``StandardScaler`` pipeline, original-space coefficients are
verified by algebraic inversion. For ``PolynomialFeatures``, the mathematics is
correctly reported in transformed-feature space; linearity refers to the
coefficients, not necessarily to a straight raw-space curve.

Inspect ``LEARN-LINEAR-PLANE`` and ``LEARN-LINEAR-POLY`` in
``notebooks/learn/learn_01_linear_regression.ipynb``, and ``LR-ND-DIAGNOSTICS``
in ``notebooks/qa/qa_01_linear.ipynb``.
