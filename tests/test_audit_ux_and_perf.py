"""Wave 3 regressions for prediction arithmetic, pipeline geometry and HTML size."""

import numpy as np
import pytest
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Perceptron, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import mlektic
from mlektic.visualization.logistic.prediction import explain_logistic_prediction


@pytest.fixture
def audit_data():
    return make_classification(n_samples=120, n_features=2, n_redundant=0,
                               n_clusters_per_class=1, random_state=7)


def _output(model, X, y, p, label):
    fig = explain_logistic_prediction(
        model, X, y, x_query=np.zeros(X.shape[1]), p_hat=p, y_hat=label,
        prediction_source="provided", show_class_labels=True, reduced_motion=True,
    )
    return "\n".join(a.text for a in fig.layout.annotations)


@pytest.mark.parametrize("dimensions", [1, 3])
def test_counterfactual_keeps_model_sigmoid_and_external_decision_separate(dimensions):
    X = np.tile([[-2.], [-1.], [1.], [2.]], (1, dimensions))
    y = np.array([0, 0, 1, 1])
    model = LogisticRegression(fit_intercept=False)
    if dimensions == 1:
        model = make_pipeline(PolynomialFeatures(2, include_bias=False), model)
    text = _output(model.fit(X, y), X, y, 0.9, 0)
    assert r"\sigma(0.0000) = 0.5000" in text
    assert r"(0.1000,\,0.9000)" in text
    assert r"\hat{p}_k=1" in text
    assert "Provided decision: 0" in text


@pytest.mark.parametrize("dimensions", [1, 2])
def test_multiclass_substitution_normalizes_model_components(dimensions):
    X = np.arange(18).reshape(-1, dimensions)
    y = np.arange(len(X)) % 3
    model = LogisticRegression(fit_intercept=False).fit(X, y)
    text = _output(model, X, y, [0.1, 0.8, 0.1], 2)
    assert r"\frac{s_{0}}{S}=0.3333" in text
    assert r"\hat{p}_k = 1" in text
    assert "Provided decision:" in text


def _update(fig, uid):
    index = next(i for i, trace in enumerate(fig.data) if trace.uid == uid)
    frame = fig.frames[-1]
    if frame.baseframe is not None:
        frame = next(f for f in fig.frames if f.name == frame.baseframe)
    return fig.data[index], frame.data[list(frame.traces).index(index)]


@pytest.mark.parametrize("estimator,lesson,kwargs,uid", [
    (KNeighborsClassifier(3), mlektic.visualize_knn, dict(ks=[1, 3]), "KNN_REGIONS"),
    (SVC(), mlektic.visualize_svm, dict(frames=3), "SVM_FIELD"),
    (SVC(), mlektic.visualize_svm_lift, dict(lift_frames=3, turn_frames=2), "LIFT_SURFACE"),
    (DecisionTreeClassifier(max_depth=3), mlektic.visualize_tree, {}, "TREE_REGIONS"),
    (RandomForestClassifier(n_estimators=4, random_state=7), mlektic.visualize_tree, {}, "BOOST_REGIONS"),
    (GradientBoostingClassifier(n_estimators=4), mlektic.visualize_boosting, {}, "BOOST_REGIONS"),
    (GaussianNB(), mlektic.visualize_gaussian_classifier, dict(frames=3), "GAUSS_REGIONS"),
    (QuadraticDiscriminantAnalysis(), mlektic.visualize_gaussian_classifier, dict(frames=3), "GAUSS_REGIONS"),
])
def test_raw_grid_matches_pipeline(audit_data, estimator, lesson, kwargs, uid):
    X, y = audit_data
    X = X * [0.5, 20] + [12, -30]
    model = make_pipeline(StandardScaler(), estimator).fit(X, y)
    fig = lesson(model, X, y, **kwargs)
    base, update = _update(fig, uid)
    grid = np.column_stack([a.ravel() for a in np.meshgrid(base.x, base.y)])
    predict = model.decision_function if isinstance(estimator, SVC) else model.predict
    np.testing.assert_allclose(np.ravel(update.z), predict(grid), atol=1e-6)
    assert update.x is None and update.y is None
    # Raster playback converts animated scatter markers to pixel-sized circles.
    markers = np.array([(s.xanchor, s.yanchor) for s in fig.frames[-1].layout.shapes
                        if s.type == "circle" and s.xref == "x" and s.visible])
    if uid == "SVM_FIELD":
        np.testing.assert_allclose(markers, X[estimator.support_])
    if uid == "GAUSS_REGIONS":
        np.testing.assert_allclose(markers[-2:], [X[y == i].mean(0) for i in (0, 1)])


def test_noninvertible_prefix_omits_gaussian_overlays(audit_data):
    X, y = audit_data
    model = make_pipeline(Normalizer(), GaussianNB()).fit(X, y)
    fig = mlektic.visualize_gaussian_classifier(model, X, y, frames=3)
    assert not any(t.uid == "GAUSS_MEANS" for t in fig.data)
    assert _update(fig, "GAUSS_REGIONS")[1].z is not None


@pytest.mark.parametrize("estimator,lesson,kwargs", [
    (KMeans(2, n_init=1, random_state=7), mlektic.visualize_kmeans, dict(max_iter=4)),
    (GaussianMixture(2, random_state=7), mlektic.visualize_gmm, {}),
    (PCA(2), mlektic.visualize_pca, dict(frames=4)),
    (PCA(2), mlektic.visualize_pca_reconstruction, {}),
    (KMeans(2, n_init=1, random_state=7), mlektic.visualize_kmeans_selection, dict(ks=[1, 2, 3])),
    (DBSCAN(), mlektic.visualize_dbscan, dict(max_frames=5)),
    (AgglomerativeClustering(), mlektic.visualize_hierarchical, dict(max_frames=5)),
    (Ridge(), mlektic.visualize_regularization, dict(frames=4)),
    (Perceptron(), mlektic.visualize_perceptron, dict(epochs=2, max_frames=4)),
])
def test_pipeline_replays(audit_data, estimator, lesson, kwargs):
    X, y = audit_data
    X = X * [0.5, 20] + [12, -30]
    model = make_pipeline(StandardScaler(), estimator).fit(X, y)
    args = [y] if isinstance(estimator, (Ridge, Perceptron)) else []
    fig = lesson(model, X, *args, **kwargs)
    assert fig.frames and fig.layout.updatemenus
    if lesson is mlektic.visualize_kmeans:
        fitted = next(t for t in fig.data if t.uid == "KMEANS_FITTED")
        np.testing.assert_allclose(np.column_stack([fitted.x, fitted.y]),
                                   model[:-1].inverse_transform(estimator.cluster_centers_))
    if lesson is mlektic.visualize_pca:
        _, feet = _update(fig, "PCA_PROJECTIONS")
        scores = model.transform(X)
        scores[:, 1] = 0
        np.testing.assert_allclose(np.column_stack([feet.x, feet.y]), model.inverse_transform(scores))
    if lesson is mlektic.visualize_pca_reconstruction:
        _, rebuilt = _update(fig, "SCREE_REBUILT_0")
        np.testing.assert_allclose(rebuilt.y, X[0])
    if lesson is mlektic.visualize_gmm:
        _, means = _update(fig, "GMM_MEANS")
        np.testing.assert_allclose(np.column_stack([means.x, means.y]), model[:-1].inverse_transform(estimator.means_))


@pytest.mark.parametrize("estimator,lesson,kwargs,frames,limit", [
    (SVC(C=2), mlektic.visualize_svm, dict(frames=10), 10, 1_200_000),
    (QuadraticDiscriminantAnalysis(), mlektic.visualize_gaussian_classifier, dict(frames=10), 10, 950_000),
    (GradientBoostingClassifier(n_estimators=15, random_state=7), mlektic.visualize_boosting,
     dict(max_frames=15), 11, 500_000),
    (KNeighborsClassifier(5), mlektic.visualize_knn, dict(ks=[1, 3, 5, 9]), 4, 200_000),
    (SVC(C=2), mlektic.visualize_svm_lift, dict(lift_frames=8, turn_frames=6), 14, 550_000),
])
def test_audit_cdn_payload_and_controls(audit_data, estimator, lesson, kwargs, frames, limit):
    X, y = audit_data
    fig = lesson(estimator.fit(X, y), X, y, **kwargs)
    assert len(fig.to_html(include_plotlyjs="cdn").encode("utf-8")) < limit
    assert len(fig.frames) == frames
    assert fig.layout.updatemenus
    assert all(menu.bordercolor == menu.bgcolor for menu in fig.layout.updatemenus)
    if lesson is mlektic.visualize_svm_lift:
        assert all(not frame.data and frame.baseframe == "7" for frame in fig.frames[8:])
    for frame in fig.frames:
        assert len(frame.traces) == len(frame.data)
        for trace in frame.data:
            if trace.type in {"heatmap", "contour", "surface", "scatter3d"}:
                assert trace.x is None and trace.y is None
