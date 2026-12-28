"""Regression tests for UX fixes, performance optimizations, and API parity."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import (
    ElasticNetCV,
    LassoCV,
    LinearRegression,
    LogisticRegression,
    Perceptron,
    Ridge,
    RidgeCV,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import mlektic
from mlektic.corpus import (
    CaptureProvenance,
    DepthPolicy,
    GlobalMathSummary,
    MathBlock,
    MathCorpusDocument,
    MathGraph,
    MathSpec,
    SnapshotBook,
    TensorMeta,
    display_corpus_html,
    export_corpus_latex,
    render_corpus_html,
    resolve_corpus_theme,
)


class _FrameLike:
    """Minimal pandas.DataFrame-like wrapper exposing ``.columns``."""

    def __init__(self, data: np.ndarray, columns: list[str]) -> None:
        self._data = np.asarray(data, dtype=float)
        self.columns = list(columns)
        self.shape = self._data.shape
        self.ndim = self._data.ndim

    def __array__(self, dtype=None):
        return np.asarray(self._data, dtype=dtype)

    def __len__(self) -> int:
        return len(self._data)

    def copy(self) -> _FrameLike:
        return _FrameLike(self._data.copy(), self.columns)


def _minimal_corpus_doc(*, title: str = "My_Model 100% & #1", block_name: str = "input_proj") -> MathCorpusDocument:
    meta = TensorMeta(shape=(1, 2), dtype="float32")
    spec = MathSpec(
        domain_map=r"\mathbb{R}^{1\times 2} \to \mathbb{R}^{1\times 2}",
        symbolic=r"\mathbf{x}",
        instantiated=r"\mathbf{x}",
        backward=r"\nabla_{\mathbf{x}}\mathcal{L}",
        math_status="specialized",
    )
    graph = MathGraph(
        root_id="root",
        blocks=(
            MathBlock(
                id="root",
                name=block_name,
                qualified_name=block_name,
                kind="root",
                role="learnable",
                label="Linear_Layer",
                parent_id=None,
                children_ids=(),
                depth=0,
                inputs=(meta,),
                outputs=(meta,),
                math=spec,
            ),
        ),
        edges=(),
        input_ids=(),
        output_ids=(),
        provenance=CaptureProvenance(
            backend="synthetic",
            kind="flat",
            subject_name="demo",
            torch_version="none",
            max_capture_depth=None,
            exact_for_input=True,
            includes_functional_ops=False,
            includes_dynamic_control_flow=False,
        ),
    )
    return MathCorpusDocument(
        title=title,
        graph=graph,
        initial_expanded_ids=(),
        depth_policy=DepthPolicy(default_depth=0).to_dict(),
        snapshots=SnapshotBook(),
        global_math=GlobalMathSummary(
            forward_tex=r"f(\mathbf{x})",
            objective_tex=None,
            optimizer_tex=None,
            scheduler_tex=None,
            total_parameters=4,
            trainable_parameters=4,
        ),
    )


def test_importing_mlektic_and_dispatch_stays_torch_free():
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys, mlektic; "
        "assert 'torch' not in sys.modules; "
        "assert 'visualize_lr' in mlektic.suggest_views(object()) or mlektic.suggest_views(object()) == (); "
        "assert 'torch' not in sys.modules"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_display_corpus_html_isolates_viewer_in_iframe():
    doc = _minimal_corpus_doc()
    with pytest.raises(ValueError, match="height"):
        display_corpus_html(doc, height=100)
    pytest.importorskip("IPython")
    wrapper = display_corpus_html(doc, height=640)
    assert wrapper.data.startswith('<iframe srcdoc="')
    assert "height: 640px;" in wrapper.data
    assert "<!doctype html>" not in wrapper.data.lower()


def test_export_corpus_latex_escapes_text_headers_and_keeps_angle_brackets():
    doc = _minimal_corpus_doc(title="My_Model 100% & #1", block_name="layer_norm_1")
    tex = export_corpus_latex(doc)
    assert r"\section*{My\_Model 100\% \& \#1}" in tex
    assert r"\subsubsection*{layer\_norm\_1 (Linear\_Layer)}" in tex

    angle_doc = _minimal_corpus_doc(title="Demo </script> Net", block_name="fc")
    assert r"\section*{Demo </script> Net}" in export_corpus_latex(angle_doc)


def test_corpus_theme_aliases_and_offline_notice():
    assert resolve_corpus_theme("academic") == "editorial"
    assert resolve_corpus_theme("classic") == "dusk"
    assert resolve_corpus_theme("accessible") == "dusk"
    assert resolve_corpus_theme("classroom") == "editorial"
    assert resolve_corpus_theme("compact") == "editorial"
    html = render_corpus_html(_minimal_corpus_doc(), theme="academic")
    assert 'class="skin-editorial"' in html
    assert 'id="katex-offline-banner"' in html


def test_knn_skips_cv_cleanly_when_k_exceeds_fold_size():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 2))
    y = (X[:, 0] > 0).astype(int)
    model = KNeighborsClassifier(n_neighbors=5).fit(X, y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig = mlektic.visualize_knn(model, X, y, ks=[1, 5, 18])
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert not user_warnings
    assert np.isnan(fig.layout.meta["mlektic_knn"]["cv_accuracy"][-1])


def test_unfitted_estimators_raise_not_fitted_error():
    rng = np.random.default_rng(1)
    X1 = rng.normal(size=(20, 1))
    y1 = 2.0 * X1[:, 0] + 1.0
    X2 = rng.normal(size=(24, 2))
    y2 = X2[:, 0] - X2[:, 1]
    c2 = (y2 > 0).astype(int)

    cases = [
        lambda: mlektic.visualize_lr_descent(LinearRegression(), X1, y1),
        lambda: mlektic.visualize_regularization(Ridge(), X2, y2),
        lambda: mlektic.visualize_tree(DecisionTreeClassifier(), X2, c2),
        lambda: mlektic.visualize_boosting(GradientBoostingRegressor(), X1, y1),
        lambda: mlektic.visualize_kmeans(KMeans(2, n_init=1), X2),
        lambda: mlektic.visualize_pca(PCA(2), X2),
        lambda: mlektic.visualize_gmm(GaussianMixture(2), X2),
        lambda: mlektic.visualize_dbscan(DBSCAN(), X2),
        lambda: mlektic.visualize_hierarchical(AgglomerativeClustering(2), X2),
    ]
    for fn in cases:
        with pytest.raises(NotFittedError):
            fn()


def test_perceptron_accepts_unfitted_pipeline():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    pipe = make_pipeline(StandardScaler(), Perceptron(random_state=0))
    fig = mlektic.visualize_perceptron(pipe, X, y, epochs=2)
    assert fig.frames


@pytest.mark.parametrize("estimator", [RidgeCV(alphas=[0.1, 1.0, 5.0]), LassoCV(cv=3), ElasticNetCV(cv=3)])
def test_regularization_supports_cv_estimators(estimator):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 2))
    y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0, 0.2, size=40)
    model = estimator.fit(X, y)
    fig = mlektic.visualize_regularization(model, X, y, frames=6)
    assert len(fig.frames) == 6
    meta = fig.layout.meta["mlektic_regularization"]
    assert meta["alpha"] == pytest.approx(float(np.asarray(model.alpha_).item()))


def test_lr_descent_supports_affine_1d_pipeline_and_rejects_polynomial():
    rng = np.random.default_rng(4)
    X = rng.uniform(100, 200, size=(40, 1))
    y = 0.5 * X[:, 0] - 40.0 + rng.normal(0, 1.0, size=40)

    for est in (LinearRegression(), Ridge(alpha=2.0)):
        pipe = make_pipeline(StandardScaler(), est).fit(X, y)
        fig = mlektic.visualize_lr_descent(pipe, X, y, steps=15, max_frames=6)
        meta = fig.layout.meta["mlektic_descent"]
        assert meta["estimator_matches_optimum"] is True
        assert "original units" in fig.layout.xaxis.title.text

    poly = make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(X, y)
    with pytest.raises(TypeError, match="affine preprocessing"):
        mlektic.visualize_lr_descent(poly, X, y)


def test_dispatch_and_suggest_views_for_sklearn():
    rng = np.random.default_rng(5)
    X1 = rng.normal(size=(30, 1))
    y1 = 2.0 * X1[:, 0]
    X2 = rng.normal(size=(40, 2))
    c2 = (X2[:, 0] + X2[:, 1] > 0).astype(int)

    lin = LinearRegression().fit(X1, y1)
    assert mlektic.suggest_views(lin)[0] == "visualize_lr"
    assert mlektic.visualize(lin, X1, y1, steps=5).frames

    km = KMeans(2, n_init=1, random_state=0).fit(X2)
    assert mlektic.suggest_views(km)[0] == "visualize_kmeans"
    assert mlektic.visualize(km, X2, max_iter=3).frames

    svc = SVC(probability=True).fit(X2, c2)
    assert mlektic.suggest_views(svc)[0] == "visualize_svm"
    assert mlektic.visualize(svc, X2, c2, frames=3).frames


def test_feature_names_and_dataframe_columns_propagate():
    rng = np.random.default_rng(6)
    X1 = rng.normal(size=(30, 1))
    y1 = 2.0 * X1[:, 0] + 1.0
    df1 = _FrameLike(X1, ["hours"])
    descent = mlektic.visualize_lr_descent(LinearRegression().fit(X1, y1), df1, y1, steps=5)
    assert descent.layout.xaxis.title.text == "hours"

    X2 = rng.normal(size=(40, 2))
    y2 = X2[:, 0] - X2[:, 1]
    c2 = (y2 > 0).astype(int)
    df2 = _FrameLike(X2, ["edad", "ingreso"])

    lr_exp = mlektic.explain_lr_prediction(LinearRegression().fit(X2, y2), df2, y2, x_query=[[0.2, 0.3]])
    assert lr_exp.layout.scene.xaxis.title.text == "edad"
    assert lr_exp.layout.scene.yaxis.title.text == "ingreso"

    log_exp = mlektic.explain_logistic_prediction(LogisticRegression().fit(X2, c2), df2, c2, x_query=[[0.2, 0.3]])
    assert log_exp.layout.scene.xaxis.title.text == "edad"
    assert log_exp.layout.scene.yaxis.title.text == "ingreso"

    knn = mlektic.visualize_knn(KNeighborsClassifier(3).fit(X2, c2), X2, c2, ks=[1, 3], feature_names=["a", "b"])
    assert knn.layout.xaxis.title.text == "a"
    assert knn.layout.yaxis.title.text == "b"

    km = mlektic.visualize_kmeans(KMeans(2, n_init=1, random_state=0).fit(X2), X2, max_iter=3, feature_names=["p", "q"])
    assert km.layout.xaxis.title.text == "p"
    assert km.layout.yaxis.title.text == "q"


def test_raster_frames_compaction_keeps_visible_markers_and_shrinks_payload():
    rng = np.random.default_rng(7)
    X2 = rng.normal(size=(120, 2))
    c3 = np.digitize(X2[:, 0] - 0.3 * X2[:, 1], [-0.5, 0.5])
    model = QuadraticDiscriminantAnalysis().fit(X2, c3)
    fig = mlektic.visualize_gaussian_classifier(model, X2, c3, frames=10)
    html_kb = len(fig.to_html(include_plotlyjs=False, full_html=False).encode("utf-8")) / 1024
    # Previously ~900+ KB for 10 frames before raster shape compaction.
    assert html_kb < 750
    hidden = [s for s in fig.frames[0].layout.shapes if s.visible is False]
    for shape in hidden:
        assert shape.x0 is None and shape.fillcolor is None


def test_neural_parity_and_corpus_eager_theme_validation():
    torch = pytest.importorskip("torch")
    from torch import nn

    from mlektic.corpus import build_math_corpus

    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))
    X = torch.randn(16, 2)
    y = (X[:, 0:1] > 0).float()
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    rec = mlektic.TorchTrainingRecorder(net, optimizer=opt, loss_fn=crit, record_every=1)
    for step in range(1, 5):
        opt.zero_grad()
        out = net(X)
        loss = crit(out, y)
        loss.backward()
        opt.step()
        rec.record(step=step, loss=loss, predictions=out, targets=y, task="classification")
    rec.close()
    hist = rec.to_history()

    assert mlektic.suggest_views(net)[0] == "visualize_nn_architecture"
    assert mlektic.visualize(net, X[:1], history=hist).data

    land = mlektic.visualize_nn(net, X, history=hist, targets=y, loss_fn=crit, view="loss_landscape", max_frames=4)
    assert land.frames

    rep = mlektic.visualize_nn_representation(net, X, hist, targets=y, frame_duration=500)
    assert rep.frames

    doc = build_math_corpus(net, X[:2], theme="academic")
    assert doc.theme == "editorial"
    with pytest.raises(ValueError, match="Unknown theme"):
        build_math_corpus(net, X[:2], theme="nonexistent_theme")
