=====================
Unsupervised learning
=====================

These lessons animate how an unsupervised method reaches its solution. Where
scikit-learn records one, each ends at the fitted estimator's own result and
records in ``fig.layout.meta`` whether the replay reached it; t-SNE and UMAP,
whose intermediate embeddings no library exposes, are labelled
reimplementations. They run in ``notebooks/learn/learn_06_unsupervised.ipynb``
(cases ``LEARN-UNSUP-KMEANS``, ``LEARN-UNSUP-PCA``, ``LEARN-UNSUP-GMM``,
``LEARN-UNSUP-DBSCAN-HIERARCHY``, ``LEARN-UNSUP-TSNE-AUTOENCODER``,
``LEARN-UNSUP-SELECTION``, and ``LEARN-UNSUP-UMAP``).

.. code-block:: python

   import numpy as np
   from sklearn.cluster import KMeans
   from sklearn.decomposition import PCA
   from sklearn.mixture import GaussianMixture
   from mlektic import visualize_gmm, visualize_kmeans, visualize_pca

   rng = np.random.default_rng(0)
   X = np.vstack([rng.normal(c, 0.9, (70, 2)) for c in [(0, 0), (3, 1), (1.5, 3)]])

   visualize_kmeans(KMeans(3, n_init=1, random_state=7).fit(X), X)
   visualize_gmm(GaussianMixture(3, init_params="random_from_data", random_state=0).fit(X), X)

   Z = rng.multivariate_normal([2, 1], [[3, 1.6], [1.6, 1.4]], 150)
   visualize_pca(PCA().fit(Z), Z)

The clustering and PCA-direction lessons need exactly two columns; project
wider data first (for example with PCA) and fit the estimator on the
projection. A data frame's
column names label the axes. Every lesson takes the visual-system options of
the other figures (theme, format, size, ``fit_width``, ``reduced_motion``).

K-Means: Lloyd's algorithm
==========================

K-Means minimises the inertia

.. math::

   J=\sum_{i=1}^{n}\lVert x_i-\mu_{c_i}\rVert^2

by alternating two steps, each of which can only lower :math:`J`:

- **assignment** :math:`c_i=\arg\min_k\lVert x_i-\mu_k\rVert^2`: every point
  takes the colour of its nearest centre, the Voronoi cell it lies in (the
  shaded regions);
- **update** :math:`\mu_k=\frac{1}{|C_k|}\sum_{i\in C_k}x_i`: every centre moves
  to the mean of its points (dotted paths).

Each iteration is two frames (``1a``, ``1u``, ``2a`` … on the slider), and the
right panel plots :math:`J` after every half-step. The run stops when an
assignment changes no point, or when the centres move less than scikit-learn's
``tol``.

The replay starts where scikit-learn starts: the same k-means++ (or random)
seeding with the estimator's ``random_state``, or its ``init`` array. With
``n_init=1`` and an integer seed it reproduces the fit exactly. With several
initialisations the estimator keeps the best one, which the replay may not
reach; the estimator's centres are always drawn as open circles and the
subtitle says whether the replay ended on them.
``fig.layout.meta["mlektic_kmeans"]`` records the steps, the inertia after
each one, and the distance to the estimator's centres.

How many clusters: elbow and silhouette
=======================================

``visualize_kmeans_selection(KMeans(...).fit(X2), X2, ks=range(1, 11))`` fits
a clone of the estimator for every :math:`k` and shows its clusters and
Voronoi cells. Inertia always falls as :math:`k` grows, so the right panel
pairs it with the mean silhouette :math:`\bar s` (right axis), where
:math:`s_i=(b_i-a_i)/\max(a_i,b_i)` compares a point's mean distance to its
own cluster (:math:`a_i`) with that to the nearest other one (:math:`b_i`).
Points with :math:`s_i<0` are marked; the elbow (the point farthest below the
chord of the inertia curve) is a dashed line and the estimator's :math:`k` a
star.

PCA: the direction of largest variance
======================================

A unit direction :math:`w=(\cos\varphi,\sin\varphi)` turns through the data;
every point projects onto it as :math:`z_i=w^\top(x_i-\bar x)`, and

.. math::

   \operatorname{Var}(z)=w^\top S\,w
   =\lambda_1\cos^2(\varphi-\varphi_1)+\lambda_2\sin^2(\varphi-\varphi_1),

with :math:`S` the sample covariance (:math:`n-1` in the denominator, as in
scikit-learn) and :math:`\lambda_1\ge\lambda_2` its eigenvalues. The sweep
starts on the second principal axis, where the variance is :math:`\lambda_2`,
and turns a quarter turn to the first, where it is :math:`\lambda_1`, the
estimator's ``explained_variance_[0]``. The red segments are the distances
from each point to the line: their mean square falls by exactly what the
variance gains, because the two always add up to the total variance
:math:`\lambda_1+\lambda_2`. Both axes share one scale, so projections are
drawn at right angles. ``fig.layout.meta["mlektic_pca"]`` records the
eigenvalues, the first direction, and every angle shown.

PCA: reconstruction from k components
-------------------------------------

``visualize_pca_reconstruction(PCA().fit(X), X, rows=[...], image_shape=None)``
rebuilds chosen rows from their first :math:`k` components,
:math:`\hat x=\bar x+W_k^\top W_k(x-\bar x)`, for :math:`k=1,2,\dots`. With
``image_shape`` (for example ``(8, 8)`` for scikit-learn's digits) the rows
are drawn as images, originals above reconstructions; otherwise as feature
profiles. The right panel is the scree plot with the kept components
highlighted and the cumulative share of the variance. When the estimator
keeps every component, the mean squared reconstruction error equals the
variance left out, :math:`\frac{n-1}{n}\sum_{j>k}\lambda_j`.

Gaussian mixtures: expectation–maximisation
===========================================

Every frame is one EM iteration:

.. math::

   \text{E:}\quad
   \gamma_{ik}=\frac{\pi_k\,\mathcal N(x_i\mid\mu_k,\Sigma_k)}
   {\sum_j\pi_j\,\mathcal N(x_i\mid\mu_j,\Sigma_j)},
   \qquad
   \text{M:}\quad
   N_k=\sum_i\gamma_{ik},\ \
   \mu_k=\frac{1}{N_k}\sum_i\gamma_{ik}x_i,\ \
   \pi_k=\frac{N_k}{n},

with :math:`\Sigma_k` the :math:`\gamma`-weighted covariance (shared, diagonal,
or spherical for the other ``covariance_type`` values). Points take the colour
of their most responsible component and fade where the responsibility is
shared; every component is drawn as its mean and its ellipses at Mahalanobis
distance 1 and 2, which hold 39% and 86% of a two-dimensional Gaussian. The
right panel plots the mean log-likelihood :math:`\frac1n\sum_i\log p(x_i)`,
which EM never lowers.

The replay is scikit-learn's own EM: a clone of the estimator, initialised
with the same settings and seed, advanced one warm-started iteration at a
time. With ``n_init=1`` and an integer ``random_state`` it is the estimator's
fit, state for state (``meta["mlektic_gmm"]["exact_replay"]``).

DBSCAN
======

``visualize_dbscan(model, X)`` grows the clusters of a fitted ``DBSCAN``. A
point is *core* when its :math:`\varepsilon`-ball holds at least
``min_samples`` points; a cluster spreads through the balls of its core
points, and whatever no cluster reaches is noise (drawn as ``×`` in the last
frame). The replay follows scikit-learn's own expansion (points in index
order, a stack of neighbours, the estimator's neighbour search), so it ends on
the estimator's ``labels_``. Core points are drawn larger, and the balls of
the core points expanded since the previous frame are outlined.

Agglomerative clustering
========================

``visualize_hierarchical(model, X)`` draws the dendrogram of the same linkage
(``ward``, ``complete``, ``average``, or ``single``) as a fitted
``AgglomerativeClustering`` and lowers a cut from many clusters to the
estimator's ``n_clusters_``; the points take the colour of their cluster at
the cut (the six largest get colours, smaller ones stay grey).

t-SNE
=====

``visualize_tsne(X, labels)`` animates t-SNE's optimisation. scikit-learn's
``TSNE`` does not expose intermediate embeddings, so the lesson runs its own
exact t-SNE (van der Maaten and Hinton, 2008): input affinities
:math:`p_{ij}` at the requested perplexity, Student-t affinities
:math:`q_{ij}` in the plane, gradient descent on
:math:`\mathrm{KL}(P\Vert Q)` with early exaggeration (×12 for 250
iterations), momentum, and adaptive gains. The figure says it is a
reimplementation. Each frame is rescaled to unit spread, because the
embedding grows by orders of magnitude; the KL divergence drops sharply when
the exaggeration ends. Exact t-SNE is quadratic in the number of rows, so the
lesson accepts at most 1000.

UMAP
====

``visualize_umap(X, labels)`` animates UMAP (McInnes, Healy and Melville,
2018) without ``umap-learn``, which exposes no intermediate embeddings either:
the lesson builds the fuzzy :math:`k`-nearest-neighbour graph
(:math:`w_{j|i}=e^{-(d_{ij}-\rho_i)/\sigma_i}`, symmetrised as
:math:`w_{j|i}+w_{i|j}-w_{j|i}w_{i|j}`), fits :math:`a` and :math:`b` of
:math:`(1+a\lVert y_i-y_j\rVert^{2b})^{-1}` to ``min_dist``, starts from the
graph's spectral embedding, and runs UMAP's stochastic gradient descent (graph
edges attract, randomly drawn pairs repel, the step shrinking linearly) in
small shuffled batches. The figure says it is a reimplementation. The right
panel plots neighbour preservation, the share of each point's input
neighbours among its nearest points in the plane, rather than the
cross-entropy: with negative sampling UMAP does not descend the exact
cross-entropy (Damrich and Hamprecht, 2021), which can rise while the
embedding improves. Both are recorded in ``fig.layout.meta["mlektic_umap"]``.
Like the t-SNE lesson it accepts at most 1000 rows.

Autoencoders
============

``visualize_autoencoder(model, encoder, X, history, labels)`` takes a PyTorch
autoencoder trained with a :class:`~mlektic.TorchTrainingRecorder`. At every
shown checkpoint it loads the recorded parameters into the model (restoring
them afterwards), maps the data through ``encoder``, and measures the
reconstruction error; the left panel draws the codes (on the principal axes
of the final codes when the bottleneck is wider than two), the right panel
the error. The recorder must capture every parameter
(``capture_weights=True`` and ``max_tensor_elements`` above the largest
layer).

What the lessons do not show
============================

- They draw two input features (t-SNE, UMAP, the autoencoder, and the PCA
  reconstruction excepted); they do not project wider data themselves.
- K-Means with ``n_init > 1`` and a mixture with ``n_init > 1`` replay one
  initialisation, which may not be the one the estimator kept.
- ``MiniBatchKMeans`` and ``BayesianGaussianMixture`` follow other updates and
  are not replayed.
