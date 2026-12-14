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
