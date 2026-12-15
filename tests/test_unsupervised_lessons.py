"""K-Means, PCA, and Gaussian-mixture lessons."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from mlektic import visualize_gmm, visualize_kmeans, visualize_pca
from mlektic.visualization.unsupervised.common import voronoi_cells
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
