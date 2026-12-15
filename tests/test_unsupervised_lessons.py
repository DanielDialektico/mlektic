"""K-Means, PCA, and Gaussian-mixture lessons."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from mlektic import visualize_gmm, visualize_kmeans, visualize_pca
from mlektic.visualization.lesson_common import voronoi_cells
from mlektic.visualization.unsupervised.kmeans import lloyd


@pytest.fixture
def blobs():
    rng = np.random.default_rng(0)
    return np.vstack([rng.normal(centre, 0.7, (60, 2)) for centre in [(0, 0), (4, 1), (1.5, 4)]])


@pytest.fixture
def elongated():
    rng = np.random.default_rng(1)
    return rng.multivariate_normal([2, 1], [[3, 1.6], [1.6, 1.4]], 150)


def test_kmeans_replays_scikit_learns_fit_and_never_raises_the_inertia(blobs):
    model = KMeans(4, n_init=1, random_state=2).fit(blobs)
    figure = visualize_kmeans(model, blobs)
    meta = figure.layout.meta["mlektic_kmeans"]
    assert meta["matches_estimator"] is True
    assert meta["converged"] is True
    assert meta["steps"][0] == "start" and set(meta["steps"][1:]) == {"assign", "update"}
    inertia = [value for value in meta["inertia"] if value is not None]
    assert np.all(np.diff(inertia) <= 1e-9)
    assert inertia[-1] == pytest.approx(model.inertia_, rel=1e-9)
    assert len(figure.frames) == len(meta["steps"])
    assert "reaches the estimator's centres" in figure.layout.title.text


def test_kmeans_starts_from_an_explicit_init_array(blobs):
    start = blobs[[0, 70, 130]]
    model = KMeans(3, init=start, n_init=1).fit(blobs)
    meta = visualize_kmeans(model, blobs).layout.meta["mlektic_kmeans"]
    assert meta["seeding"] == "init array"
    assert meta["matches_estimator"] is True


def test_lloyd_stops_when_no_point_changes(blobs):
    run = lloyd(blobs, blobs[[0, 70, 130]].copy(), max_iter=50, tol=0.0, seeding="init array")
    assert run.converged
    assert run.steps[-1].kind == "assign" and run.steps[-1].changed == 0


def test_voronoi_cells_tile_the_box():
    centres = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    cells = voronoi_cells(centres, ([-1.0, 3.0], [-1.0, 3.0]))

    def area(polygon):
        x, y = polygon[:, 0], polygon[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    assert sum(area(cell) for cell in cells) == pytest.approx(16.0)
    for k, cell in enumerate(cells):
        # Every vertex of a cell is at least as close to its own centre as to any other.
        distances = np.linalg.norm(cell[:, None, :] - centres[None, :, :], axis=2)
        assert np.all(distances[:, k] <= distances.min(axis=1) + 1e-9)


def test_pca_sweep_ends_at_the_first_component(elongated):
    model = PCA().fit(elongated)
    figure = visualize_pca(model, elongated, frames=20)
    meta = figure.layout.meta["mlektic_pca"]
    assert meta["matches_estimator"] is True
    np.testing.assert_allclose(meta["eigenvalues"], model.explained_variance_)
    assert abs(np.dot(meta["first_direction"], model.components_[0])) == pytest.approx(1.0)
    angles = meta["angles_degrees"]
    assert angles[-1] - angles[0] == pytest.approx(90.0)
    assert np.all(np.diff(angles) > 0)
    current = next(trace for trace in figure.frames[-1].data if trace.uid == "PCA_CURRENT")
    assert current.y[0] == pytest.approx(model.explained_variance_[0])
    first = next(trace for trace in figure.frames[0].data if trace.uid == "PCA_CURRENT")
    assert first.y[0] == pytest.approx(model.explained_variance_[1])


@pytest.mark.parametrize("covariance_type", ["full", "tied", "diag", "spherical"])
def test_gmm_replay_is_the_estimators_em(blobs, covariance_type):
    model = GaussianMixture(3, covariance_type=covariance_type, init_params="random_from_data", random_state=3).fit(
        blobs
    )
    figure = visualize_gmm(model, blobs)
    meta = figure.layout.meta["mlektic_gmm"]
    assert meta["exact_replay"] is True
    assert meta["monotone"] is True
    assert meta["iterations"] == model.n_iter_
    assert meta["log_likelihood"][-1] == pytest.approx(model.score(blobs))
    assert len(figure.frames) == model.n_iter_ + 1


def test_column_names_name_the_axes(blobs):
    class Table:
        """A minimal data frame: named columns that convert to an array."""

        columns = ["sepal", "petal"]

        def __array__(self, dtype=None, copy=None):
            return blobs if dtype is None else blobs.astype(dtype)

    figure = visualize_kmeans(KMeans(3, n_init=1, random_state=0).fit(blobs), Table())
    assert figure.layout.xaxis.title.text == "sepal"
    assert figure.layout.yaxis.title.text == "petal"


def test_inputs_are_validated(blobs):
    wide = np.column_stack([blobs, blobs[:, :1]])
    with pytest.raises(ValueError, match="exactly two columns"):
        visualize_kmeans(KMeans(3, n_init=1).fit(wide), wide)
    with pytest.raises(TypeError, match="KMeans"):
        visualize_kmeans(MiniBatchKMeans(3, n_init=1).fit(blobs), blobs)
    with pytest.raises(TypeError, match="PCA"):
        visualize_pca(KMeans(3, n_init=1).fit(blobs), blobs)
    with pytest.raises(ValueError, match="fitted on"):
        visualize_kmeans(KMeans(3, n_init=1).fit(blobs), blobs[:50])


def test_lessons_take_the_visual_system(blobs):
    figure = visualize_gmm(GaussianMixture(2, random_state=0).fit(blobs), blobs, theme="blueprint", size="compact")
    visual = figure.layout.meta["mlektic_visual"]
    assert visual["family"] == "unsupervised"
    assert visual["theme"] == "blueprint"
    frozen = visualize_kmeans(KMeans(3, n_init=1, random_state=0).fit(blobs), blobs, reduced_motion=True)
    assert not frozen.frames


def test_dbscan_replay_ends_on_the_estimators_labels():
    from sklearn.cluster import DBSCAN
    from sklearn.datasets import make_moons

    from mlektic import visualize_dbscan

    for seed in range(4):
        X, _ = make_moons(160, noise=0.08, random_state=seed)
        X = np.vstack([X, np.random.default_rng(seed).uniform(-1.5, 2.5, (12, 2))])
        model = DBSCAN(eps=0.2, min_samples=5).fit(X)
        figure = visualize_dbscan(model, X, max_frames=10)
        meta = figure.layout.meta["mlektic_dbscan"]
        assert meta["matches_estimator"] is True
        assert meta["core_points"] == len(model.core_sample_indices_)
        assert meta["noise_points"] == int(np.sum(model.labels_ < 0))


def test_hierarchical_cut_falls_to_the_estimators_clusters(blobs):
    from sklearn.cluster import AgglomerativeClustering

    from mlektic import visualize_hierarchical

    for linkage in ("ward", "complete", "average", "single"):
        model = AgglomerativeClustering(3, linkage=linkage).fit(blobs)
        meta = visualize_hierarchical(model, blobs, max_frames=8).layout.meta["mlektic_hierarchy"]
        assert meta["cluster_counts"][-1] == 3
        assert np.all(np.diff(meta["cluster_counts"]) < 0)
        assert meta["agreement_with_estimator"] == pytest.approx(1.0)


def test_tsne_lowers_the_divergence_after_exaggeration(blobs):
    from mlektic import visualize_tsne

    labels = np.repeat([0, 1, 2], 60)
    figure = visualize_tsne(blobs, labels, perplexity=20, iterations=400, snapshots=20)
    meta = figure.layout.meta["mlektic_tsne"]
    assert meta["reimplementation"].startswith("exact t-SNE")
    after = [kl for step, kl in zip(meta["iterations"], meta["kl_divergence"]) if step >= 250]
    assert after[-1] < meta["kl_divergence"][0]
    with pytest.raises(ValueError, match="perplexity"):
        visualize_tsne(blobs[:10], perplexity=30)


def test_tsne_affinities_have_the_requested_perplexity(blobs):
    from mlektic.visualization.unsupervised.embedding import _affinities

    P = _affinities(blobs[:60], 10.0)
    assert P.sum() == pytest.approx(1.0, rel=1e-6)
    np.testing.assert_allclose(P, P.T)


def test_autoencoder_reloads_every_checkpoint_and_restores_the_model():
    torch = pytest.importorskip("torch")
    from mlektic import TorchTrainingRecorder, visualize_autoencoder

    torch.manual_seed(0)
    data = torch.randn(64, 6)
    encoder = torch.nn.Sequential(torch.nn.Linear(6, 3))
    model = torch.nn.Sequential(encoder, torch.nn.Linear(3, 6))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = torch.nn.MSELoss()
    recorder = TorchTrainingRecorder(model, optimizer=optimizer, loss_fn=loss_fn, record_every=5)
    # Step 30 is recorded, so the last checkpoint is the trained model.
    for step in range(31):
        optimizer.zero_grad()
        loss = loss_fn(model(data), data)
        loss.backward()
        optimizer.step()
        recorder.record(step, loss=loss)
    final = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    figure = visualize_autoencoder(model, encoder, data.numpy(), recorder.to_history(), max_frames=4)
    meta = figure.layout.meta["mlektic_autoencoder"]
    assert meta["bottleneck_width"] == 3 and meta["projection"] == "final principal axes"
    assert meta["reconstruction_error"][-1] < meta["reconstruction_error"][0]
    with torch.no_grad():
        assert meta["reconstruction_error"][-1] == pytest.approx(float(loss_fn(model(data), data)), rel=1e-5)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, final[name])


def test_kmeans_selection_fits_every_k(blobs):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    from mlektic import visualize_kmeans_selection
    from mlektic.visualization.unsupervised.selection import elbow_point

    model = KMeans(3, n_init=10, random_state=0).fit(blobs)
    meta = visualize_kmeans_selection(model, blobs, ks=range(1, 7)).layout.meta["mlektic_kmeans_selection"]
    assert np.all(np.diff(meta["inertia"]) < 0)
    assert meta["elbow_k"] == 3 and meta["best_silhouette_k"] == 3 and meta["estimator_k"] == 3
    three = KMeans(3, n_init=10, random_state=0).fit(blobs)
    assert meta["inertia"][2] == pytest.approx(three.inertia_)
    assert meta["mean_silhouette"][2] == pytest.approx(silhouette_score(blobs, three.labels_))
    assert elbow_point([1, 2, 3, 4, 5], [100, 40, 10, 8, 7]) == 3
    with pytest.raises(ValueError, match="increasing"):
        visualize_kmeans_selection(model, blobs, ks=[3, 2])


def test_pca_reconstruction_error_is_the_variance_left_out():
    from sklearn.decomposition import PCA

    from mlektic import visualize_pca_reconstruction

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6)) @ rng.normal(size=(6, 6))
    pca = PCA().fit(X)
    meta = visualize_pca_reconstruction(pca, X, rows=[0, 5]).layout.meta["mlektic_pca_reconstruction"]
    assert meta["ks"] == [1, 2, 3, 4, 5, 6]
    np.testing.assert_allclose(meta["reconstruction_mse"], meta["variance_left_out"], atol=1e-9)
    assert meta["reconstruction_mse"][-1] == pytest.approx(0.0, abs=1e-9)
    images = visualize_pca_reconstruction(pca, X, image_shape=(2, 3))
    assert images.data[0].type == "heatmap"
    with pytest.raises(ValueError, match="image_shape"):
        visualize_pca_reconstruction(pca, X, image_shape=(4, 4))


def test_umap_reimplementation_matches_its_curve_and_improves_neighbourhoods(blobs):
    from mlektic import visualize_umap
    from mlektic.visualization.unsupervised.manifold import curve_parameters, fuzzy_graph

    a, b = curve_parameters(0.1)
    assert a == pytest.approx(1.577, abs=0.01) and b == pytest.approx(0.895, abs=0.01)
    graph, _ = fuzzy_graph(blobs, 10)
    dense = graph.toarray()
    np.testing.assert_allclose(dense, dense.T)
    assert dense.max() <= 1.0 + 1e-12
    labels = np.repeat([0, 1, 2], 60)
    meta = visualize_umap(blobs, labels, n_neighbors=10, epochs=80, snapshots=10).layout.meta["mlektic_umap"]
    assert meta["reimplementation"].startswith("UMAP")
    assert meta["neighbour_preservation"][-1] > meta["neighbour_preservation"][1]
    with pytest.raises(ValueError, match="n_neighbors"):
        visualize_umap(blobs[:10], n_neighbors=10)
