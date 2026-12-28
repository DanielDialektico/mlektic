==================
Supervised lessons
==================

These lessons animate one idea each. Every one ends at the fitted estimator's
own state (or, for the threshold and bias–variance lessons, marks it) and
records what it drew in ``fig.layout.meta``. They take the visual-system
options of the other figures (theme, format, size, ``fit_width``,
``reduced_motion``). Two-input lessons accept ``feature_names`` in addition to
DataFrame column names, and ``density`` is recorded in
``fig.layout.meta["mlektic_visual"]`` while keeping lesson layouts compact.

Every lesson below runs in ``notebooks/learn/learn_07_supervised_lessons.ipynb``
(cases ``LEARN-SUP-REGULARIZATION``, ``LEARN-SUP-BIAS-THRESHOLD``,
``LEARN-SUP-TREES-BOOSTING``, ``LEARN-SUP-KNN-SVM``, ``LEARN-SUP-SVM-LIFT``,
``LEARN-SUP-CALIBRATION``, and ``LEARN-SUP-GAUSSIAN-PERCEPTRON``); the
gradient-descent lesson for linear models is in :doc:`linear_lesson`.

Regularization paths
====================

``visualize_regularization(model, X, y)`` takes a fitted ``Ridge``,
``RidgeCV``, ``Lasso``, ``LassoCV``, ``ElasticNet``, or ``ElasticNetCV`` and
lowers :math:`\alpha` from a penalty strong enough to
(nearly) zero every coefficient down to the estimator's own, refitting a clone
at every step. The right panel draws each coefficient's path against
:math:`\alpha` (log scale, strongest penalty on the left; the faint tail
continues towards least squares).

A penalised fit is also a constrained one: :math:`\theta(\alpha)` minimises the
residual sum of squares over the region where the penalty is at most its own
value. With two inputs the left panel is the coefficient plane: the
least-squares solution :math:`\hat\theta`, the RSS contours around it, the
penalty region at the current :math:`\alpha` (a circle for Ridge, a diamond for
Lasso, a rounded diamond for ElasticNet) and the contour that touches it at
:math:`\theta(\alpha)`. The diamond's corners are why Lasso sets coefficients
exactly to zero. With any other number of inputs the left panel is a bar per
coefficient. The objective is written in scikit-learn's own scale:
:math:`\lVert y-X\theta\rVert^2+\alpha\lVert\theta\rVert_2^2` for Ridge and
:math:`\frac{1}{2n}\lVert y-X\theta\rVert^2+\alpha P(\theta)` for Lasso and
ElasticNet.

Bias and variance
=================

``visualize_bias_variance(X, y, degrees=range(1, 13))`` fits a polynomial of
every degree (polynomial features, standardisation, then least squares or the
``estimator`` you pass) to a training split. The left panel draws the curve
over the training points and the held-out validation points (open circles);
the right panel draws both mean squared errors per degree. Low degrees miss
the shape and both errors are high (bias); high degrees chase the training
noise, so training error keeps falling while validation error rises
(variance). The degree with the lowest validation error is starred.

Decision threshold
==================

``visualize_threshold(model, X_test, y_test)`` takes a binary classifier with
``predict_proba`` (or ``decision_function``) and lowers the threshold
:math:`\tau` from above the highest score to below the lowest. Four panels
move together: the score distribution of each class with :math:`\tau`, a point
along the ROC curve (true- against false-positive rate, AUC in the legend), a
point along the precision–recall curve, and the confusion matrix. The
estimator's own threshold (0.5, or decision value 0) is starred on both
curves.

Calibration
===========

``visualize_calibration(model, X_test, y_test, n_bins=10)`` asks whether the
probabilities mean what they say: among the points given about 0.7, are about
70% positive? It bins the predicted probabilities (``strategy="uniform"`` or
``"quantile"``, exactly as ``sklearn.calibration.calibration_curve``) and adds
one bin per frame: the point (mean predicted probability :math:`\bar p_b`,
observed fraction of positives :math:`\bar y_b`), the gap to the diagonal, and
its share of the expected calibration error
:math:`\mathrm{ECE}=\sum_b\frac{n_b}{n}\lvert\bar p_b-\bar y_b\rvert`. The
right panel is the histogram of the probabilities with the current bin
highlighted; the Brier score is in the equations. Points below the diagonal
are over-confident, above it under-confident.

Decision trees
==============

``visualize_tree(model, X, y)`` shows a fitted ``DecisionTreeClassifier`` (two
inputs) or ``DecisionTreeRegressor`` (one input) cut at depth 0, 1, 2, …: the
leaf rectangles shaded by majority class, or the step function. Every split
maximises the impurity decrease
:math:`\Delta=G(\text{node})-\frac{n_L}{n}G(L)-\frac{n_R}{n}G(R)`; the state
line names the best new split of each level, and the right panel plots the
weighted impurity of the leaves and the training score per depth.

Boosting
========

``visualize_boosting(model, X, y)`` replays ``staged_predict``:
scikit-learn's own record of a ``GradientBoosting*`` or ``AdaBoost*`` ensemble
after every stage, :math:`F_m(x)=F_{m-1}(x)+\nu\,h_m(x)`. Every frame is a
genuine state of the fitted model. A regressor (one input) shows the
prediction and its residuals; a classifier (two inputs) its decision regions.
The right panel plots the training error per stage; frames are spaced
geometrically because early stages change the most.

k-nearest neighbours and support-vector margins
===============================================

``visualize_knn(model, X, y)`` refits a ``KNeighborsClassifier`` for
:math:`k = 1, 2, \dots`: at :math:`k=1` every training point owns its cell and
training accuracy is 1; larger :math:`k` smooths the boundary. The right panel
compares training with five-fold cross-validated accuracy and stars the
estimator's :math:`k`.

``visualize_svm(model, X, y)`` raises :math:`C` of a binary ``SVC`` from 1/100
of the estimator's to its own. The left panel shades :math:`f(x)`, draws the
boundary :math:`f(x)=0` and the margins :math:`f(x)=\pm1`, and circles the
support vectors; small :math:`C` buys a wide margin with many violations. The
right panel plots the fraction of support vectors and the training accuracy;
a linear kernel also reports the margin width :math:`2/\lVert w\rVert`.

``visualize_svm_lift(model, X, y)`` shows why a kernel SVM's curved boundary
is still a hyperplane: :math:`f(x)=\langle w,\varphi(x)\rangle+b` is linear in
the kernel's feature space. The points and the surface :math:`z=f(x)` rise
from the input plane to their heights; the boundary is where the surface
crosses the plane :math:`f=0`, the margins where it crosses :math:`f=\pm1`,
and support vectors (drawn larger) lie between them. The camera then turns to
a low side view. 3D frames redraw WebGL, so they play more slowly.

Gaussian class models: LDA, QDA, naive Bayes
============================================

``visualize_gaussian_classifier(model, X, y)`` takes a fitted
``LinearDiscriminantAnalysis``, ``QuadraticDiscriminantAnalysis``, or
``GaussianNB`` on two inputs. All three predict
:math:`\arg\max_k \pi_k\,\mathcal N(x;\mu_k,\Sigma_k)` and differ in
:math:`\Sigma_k`: one pooled matrix (LDA, linear boundaries), one per class
(QDA, quadratic boundaries), or a diagonal one per class (naive Bayes). Their
fit is closed-form, so the lesson shows what it is made of: every frame
refits a clone on the first :math:`m` points of a class-balanced shuffled
order and draws the class means, the 1σ and 2σ ellipses, and the regions; the
last frame uses every point and is the estimator's own fit. The right panel
compares accuracy on the points used with accuracy on all of them.

The perceptron
==============

``visualize_perceptron(Perceptron(), X, y)`` replays the perceptron rule with
scikit-learn's own updates: a clone is fed one point at a time with
``partial_fit``, and each frame is one change of the weights,
:math:`w\leftarrow w+\eta\,y_ix_i` for a misclassified :math:`x_i`. The frame
shows the boundary before and after, the point that moved it, the predicted
half-plane, and the points still misclassified, whose count the right panel
plots. The replay stops after an epoch without updates (on separable data it
always comes, after at most :math:`(R/\gamma)^2` updates) or after
``epochs`` passes; only the estimator's settings are used, not its fit.
