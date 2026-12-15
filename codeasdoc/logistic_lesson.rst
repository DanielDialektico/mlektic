First rigorous logistic-regression lesson
============================================================

Binary logistic regression connects a linear score to the positive fitted-class
probability:

.. math::

   z=\theta_0+\mathbf{x}^{\mathsf T}\boldsymbol\theta,
   \qquad \hat p_1=\sigma(z)=\frac{1}{1+e^{-z}}.

The class decision uses a documented threshold. Class indices follow
``estimator.classes_`` exactly. Semantic labels are opt-in presentation through
``show_class_labels=True``; they never change the probability mathematics.

.. code-block:: python

   fig = visualize_logistic(
       model,
       X,
       y,
       threshold=0.65,
       show_loss=True,
       detail="complete",
       show_class_labels=False,
   )

With one input, the decision is a point on the axis. A dotted line marks
where the probability curve crosses the threshold, labelled with its value and
moving with the curve, at every detail level:

.. math::

   \hat p_1(x^\ast)=\tau
   \iff
   x^\ast=\frac{\ln\dfrac{\tau}{1-\tau}-\theta_0}{\theta_1}.

A model with transformed features, such as ``PolynomialFeatures``, can cross
the threshold more than once; every crossing in the plotted range is marked.
The fitted values are stored in ``fig.layout.meta["mlektic_decision_point"]``.
The horizontal threshold line itself is drawn with academic or complete detail,
or a threshold other than 0.5.

Logistic figures show the log-loss panel and the metric cards by default
(``show_loss=True``), like linear figures; ``show_loss=False`` hides them.

For multiclass estimators, Mlektic resolves supported multinomial Softmax or
normalized one-vs-rest sigmoid semantics and preserves fitted class order.
``class_focus`` reduces visible surface clutter without discarding the complete
probability vector from metadata.

With two inputs, multiclass probabilities are shown from above by default
(``probability_view="auto"``, which selects ``"regions"`` exactly for
two-input multiclass models). The classic view, one 3D probability surface per
class, remains available:

.. code-block:: python

   visualize_logistic(model, X, y)                              # regions
   visualize_logistic(model, X, y, probability_view="surfaces")  # 3D surfaces

Each class colours the inputs where it is the most probable class. Its colour
grows stronger with its margin over the runner-up, ``p̂_k − max_{j≠k} p̂_j``,
so it fades to transparent at the decision boundary, where a line marks margin
zero. Data points keep their observed class colour, so a misclassified point
stands out against the region around it. Equations, metrics, the loss panel,
and ``class_focus`` work as in the surface view, and frames are cheaper to
redraw.

What is exact?
==============

Fitted scores, ``predict_proba`` values, class order, and the final state are
model-verified. Scikit-learn does not expose its original private optimization
trajectory, so intermediate states retain explicit replay or interpolation
labels.

Inspect ``LEARN-LOGISTIC-BINARY`` and ``LEARN-LOGISTIC-MULTI`` in
``notebooks/learn/learn_02_logistic_regression.ipynb``, and
``LOG-MULTI-REGIONS`` in ``notebooks/qa/qa_02_logistic.ipynb``.
