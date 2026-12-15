r"""t-SNE optimisation and an autoencoder's latent space during training.

t-SNE matches neighbour probabilities: :math:`p_{ij}` from Gaussian kernels
in the input (each bandwidth set so its row has the requested perplexity),
:math:`q_{ij}\propto(1+\lVert y_i-y_j\rVert^2)^{-1}` in the plane, and moves the
points down the gradient of :math:`\mathrm{KL}(P\,\Vert\,Q)`.  scikit-learn does
not expose intermediate embeddings, so the lesson runs its own exact t-SNE
(van der Maaten and Hinton, 2008: early exaggeration, momentum, gains) and
says so.  Each frame is rescaled to unit spread, because the embedding grows
by orders of magnitude while it settles.

The autoencoder lesson reloads the parameters a ``TorchTrainingRecorder``
captured and pushes the data through the encoder at every checkpoint: the
codes (projected on their principal axes when the bottleneck is wider than
two) and the reconstruction error.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from ..lesson_common import annotation_rows, color, finish_layout, fmt, record

TSNE_META_KEY = "mlektic_tsne"
AUTOENCODER_META_KEY = "mlektic_autoencoder"


def _affinities(X: np.ndarray, perplexity: float) -> np.ndarray:
    """Symmetric input affinities ``P`` with each row at the requested perplexity."""
    n = len(X)
    distances = np.square(X[:, None, :] - X[None, :, :]).sum(axis=2)
    target = np.log(perplexity)
    conditional = np.zeros((n, n))
    for i in range(n):
        row = np.delete(distances[i], i)
        low, high, beta = 0.0, np.inf, 1.0
        for _ in range(64):
            weights = np.exp(-(row - row.min()) * beta)
            total = weights.sum()
            probabilities = weights / total
            entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-300)))
            if abs(entropy - target) < 1e-5:
                break
            if entropy > target:
                low = beta
                beta = beta * 2 if high == np.inf else (beta + high) / 2
            else:
                high = beta
                beta = (beta + low) / 2
        conditional[i, np.arange(n) != i] = probabilities
    joint = (conditional + conditional.T) / (2 * n)
    return np.maximum(joint, 1e-12)


def run_tsne(
    X: np.ndarray,
    *,
    perplexity: float = 30.0,
    iterations: int = 750,
    exaggeration: float = 12.0,
    exaggeration_iterations: int = 250,
    learning_rate: float | None = None,
    random_state: int | None = 0,
    snapshots: int = 50,
) -> dict[str, Any]:
    """Exact t-SNE with the published optimiser; returns snapshots and the KL divergence."""
    n = len(X)
    P = _affinities(X, perplexity)
    rng = np.random.default_rng(random_state)
    Y = rng.normal(scale=1e-4, size=(n, 2))
    velocity = np.zeros_like(Y)
    gains = np.ones_like(Y)
    eta = max(n / exaggeration / 4.0, 50.0) if learning_rate is None else float(learning_rate)
    keep = set(np.unique(np.round(np.geomspace(1, iterations, snapshots)).astype(int)).tolist()) | {0}
    frames, kl, steps = [], [], []
    for t in range(iterations + 1):
        squared = np.square(Y[:, None, :] - Y[None, :, :]).sum(axis=2)
        kernel = 1.0 / (1.0 + squared)
        np.fill_diagonal(kernel, 0.0)
        Q = np.maximum(kernel / kernel.sum(), 1e-12)
        if t in keep:
            frames.append(Y.copy())
            steps.append(t)
            kl.append(float(np.sum(P * np.log(P / Q))))
        if t == iterations:
            break
        scale = exaggeration if t < exaggeration_iterations else 1.0
        gradient = 4.0 * ((scale * P - Q) * kernel)[:, :, None] * (Y[:, None, :] - Y[None, :, :])
        gradient = gradient.sum(axis=1)
        momentum = 0.5 if t < exaggeration_iterations else 0.8
        same = np.sign(gradient) == np.sign(velocity)
        gains = np.where(same, gains * 0.8, gains + 0.2).clip(0.01)
        velocity = momentum * velocity - eta * gains * gradient
        Y = Y + velocity
        Y = Y - Y.mean(axis=0)
    return {"frames": frames, "steps": steps, "kl": kl, "learning_rate": eta,
            "exaggeration_iterations": exaggeration_iterations}


def _standardised(Y: np.ndarray) -> np.ndarray:
    centred = Y - Y.mean(axis=0)
    spread = float(np.sqrt(np.mean(np.sum(centred**2, axis=1)))) or 1.0
    return centred / spread


def _coloured_points(Y: np.ndarray, labels: np.ndarray | None, classes: list, uid: str) -> list[go.Scatter]:
    if labels is None:
        return [go.Scatter(x=Y[:, 0], y=Y[:, 1], mode="markers", name="Data",
                           marker=dict(size=6, color="#8fb8de", line=dict(color="rgba(0,0,0,0.35)", width=0.5)),
                           hoverinfo="skip", uid=uid)]
    traces = []
    for k, label in enumerate(classes):
        mask = labels == label
        traces.append(go.Scatter(x=Y[mask, 0], y=Y[mask, 1], mode="markers", name=f"class {label}",
                                 marker=dict(size=6, color=color(k), line=dict(color="rgba(0,0,0,0.35)", width=0.5)),
                                 hovertemplate=f"class {label}<extra></extra>", uid=f"{uid}_{k}"))
    return traces


def build_tsne_figure(
    run: dict[str, Any],
    labels: np.ndarray | None,
    *,
    perplexity: float,
    title: str,
    dec: int = 3,
    frame_duration: int = 150,
    theme: str | None = None,
) -> go.Figure:
    """The embedding at selected iterations (left) and the KL divergence (right)."""
    classes = [] if labels is None else list(np.unique(labels))
    shown = [_standardised(Y) for Y in run["frames"]]
    # Frame the final embedding; the round early clouds may run slightly past it.
    reach = float(np.abs(shown[-1]).max()) * 1.15
    steps, kl = run["steps"], run["kl"]
    fig = go.Figure()
    for trace in _coloured_points(shown[0], labels, classes, "TSNE_POINTS"):
        fig.add_trace(trace)
    points = len(fig.data)
    fig.add_trace(go.Scatter(x=[run["exaggeration_iterations"]] * 2, y=[0, max(kl) * 1.05], mode="lines",
                             line=dict(color="rgba(255,209,102,0.7)", dash="dash"), name="End of early exaggeration",
                             xaxis="x2", yaxis="y2", hoverinfo="skip", uid="TSNE_EXAGGERATION"))

    def right(t: int) -> list[go.Scatter]:
        return [go.Scatter(x=[max(s, 1) for s in steps[: t + 1]], y=kl[: t + 1], mode="lines+markers",
                           name="KL(P ‖ Q)", line=dict(color="#ab63fa", width=2.5), xaxis="x2", yaxis="y2",
                           hovertemplate="iteration %{x}<br>KL=%{y:.4f}<extra></extra>", uid="TSNE_KL")]

    for trace in right(0):
        fig.add_trace(trace)
    animated = list(range(points)) + [points + 1]
    equations = [
        r"$p_{j|i}\propto e^{-\lVert x_i-x_j\rVert^2/2\sigma_i^2},\ \ p_{ij}=\frac{p_{j|i}+p_{i|j}}{2n};\qquad "
        r"q_{ij}=\frac{(1+\lVert y_i-y_j\rVert^2)^{-1}}{\sum_{k\ne l}(1+\lVert y_k-y_l\rVert^2)^{-1}}$",
        r"$\frac{\partial\,\mathrm{KL}}{\partial y_i}=4\sum_j\left(p_{ij}-q_{ij}\right)"
        r"\frac{y_i-y_j}{1+\lVert y_i-y_j\rVert^2}$",
    ]

    def state(t: int) -> str:
        phase = r"\text{early exaggeration } (\times12)" if steps[t] < run["exaggeration_iterations"] else r"\text{free}"
        return rf"$\text{{iteration}}\ {steps[t]}:\quad \mathrm{{KL}}(P\Vert Q)={fmt(kl[t], dec)},\quad {phase}$"

    def left(t: int) -> list[go.Scatter]:
        return _coloured_points(shown[t], labels, classes, "TSNE_POINTS")

    fig.frames = [
        go.Frame(name=str(t), data=[*left(t), *right(t)], traces=animated,
                 layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(len(steps))
    ]
    finish_layout(
        fig,
        title=title,
        subtitle=(
            f"Exact t-SNE reimplemented (scikit-learn exposes no intermediate embeddings) · perplexity {perplexity:g} · "
            "each frame rescaled to unit spread"
        ),
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(steps))],
        slider_labels=[str(s) for s in steps],
        slider_prefix="Iteration: ",
        frame_duration=frame_duration,
        feature_names=["t-SNE 1", "t-SNE 2"],
        left_ranges=([-reach, reach], [-reach, reach]),
        right_axes={"x": dict(title="iteration", type="log", range=[0, float(np.log10(max(steps[-1], 2))) + 0.05]),
                    "y": dict(title="KL divergence", range=[0, max(kl) * 1.05])},
        theme=theme,
    )
    record(fig, TSNE_META_KEY, {
        "reimplementation": "exact t-SNE (van der Maaten and Hinton, 2008)", "perplexity": perplexity,
        "iterations": steps, "kl_divergence": kl, "learning_rate": run["learning_rate"],
        "exaggeration_iterations": run["exaggeration_iterations"], "display": "each frame rescaled to unit spread",
    })
    return fig


def autoencoder_states(model: Any, encoder: Any, X: np.ndarray, history: dict[str, Any], max_frames: int) -> dict:
    """Codes and reconstruction error at every recorded checkpoint (parameters restored afterwards)."""
    import torch

    steps = np.asarray(history["steps"])
    parameters = history["parameters"]
    names = [name for name, _ in model.named_parameters()]
    missing = [name for name in names if len(parameters.get(name, [])) != len(steps)]
    if missing:
        raise ValueError(
            "The history lacks full parameters for " + ", ".join(missing[:3])
            + "; record with capture_weights=True and a max_tensor_elements above the largest layer."
        )
    shown = np.unique(np.round(np.linspace(0, len(steps) - 1, min(max_frames, len(steps)))).astype(int))
    original = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    inputs = torch.as_tensor(X, dtype=next(model.parameters()).dtype)
    codes, errors = [], []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for index in shown:
                for name, tensor in model.named_parameters():
                    tensor.copy_(torch.as_tensor(np.asarray(parameters[name][index]), dtype=tensor.dtype))
                codes.append(encoder(inputs).detach().cpu().numpy().reshape(len(X), -1))
                errors.append(float(torch.mean((model(inputs) - inputs) ** 2)))
    finally:
        model.load_state_dict(original)
        model.train(was_training)
    return {"steps": steps[shown].tolist(), "codes": codes, "errors": errors}


def build_autoencoder_figure(
    states: dict[str, Any],
    labels: np.ndarray | None,
    *,
    title: str,
    dec: int = 4,
    frame_duration: int = 300,
    theme: str | None = None,
) -> go.Figure:
    """Latent codes at every checkpoint (left) and the reconstruction error (right)."""
    width = states["codes"][0].shape[1]
    final = states["codes"][-1]
    projected = width > 2
    if projected:
        centre = final.mean(axis=0)
        _, _, axes = np.linalg.svd(final - centre, full_matrices=False)
        to_plane = axes[:2].T
        codes = [(code - centre) @ to_plane for code in states["codes"]]
    elif width == 1:
        codes = [np.column_stack([code[:, 0], np.zeros(len(code))]) for code in states["codes"]]
    else:
        codes = states["codes"]
    every = np.vstack(codes)
    pad = 0.08 * (np.ptp(every, axis=0) + 1e-9)
    box = ([float(every[:, 0].min() - pad[0]), float(every[:, 0].max() + pad[0])],
           [float(every[:, 1].min() - pad[1]), float(every[:, 1].max() + pad[1])])
    classes = [] if labels is None else list(np.unique(labels))
    steps, errors = states["steps"], states["errors"]
    fig = go.Figure()
    for trace in _coloured_points(codes[0], labels, classes, "AE_CODES"):
        fig.add_trace(trace)
    points = len(fig.data)

    def right(t: int) -> list[go.Scatter]:
        return [go.Scatter(x=steps[: t + 1], y=errors[: t + 1], mode="lines+markers", name="Reconstruction error",
                           line=dict(color="#ab63fa", width=2.5), xaxis="x2", yaxis="y2",
                           hovertemplate="step %{x}<br>error=%{y:.5f}<extra></extra>", uid="AE_ERROR")]

    for trace in right(0):
        fig.add_trace(trace)
    animated = list(range(points)) + [points]
    objective = r"\min_{\phi,\theta}\ \frac{1}{nd}\sum_{i=1}^{n}\lVert x_i-\hat x_i\rVert^2"
    if projected:
        objective += rf"\qquad \text{{codes in }}\mathbb{{R}}^{{{width}}}\text{{, drawn on their final principal axes}}"
    equations = [r"$z=g_\phi(x),\qquad \hat x=f_\theta(z)=f_\theta\!\left(g_\phi(x)\right)$", f"${objective}$"]

    def state(t: int) -> str:
        return rf"$\text{{step}}\ {steps[t]}:\quad \text{{reconstruction error}}={fmt(errors[t], dec)}$"

    fig.frames = [
        go.Frame(name=str(t), data=[*_coloured_points(codes[t], labels, classes, "AE_CODES"), *right(t)],
                 traces=animated, layout=go.Layout(annotations=annotation_rows([*equations, state(t)], theme=theme)))
        for t in range(len(steps))
    ]
    finish_layout(
        fig,
        title=title,
        subtitle=f"Recorded checkpoints reloaded into the model · {len(steps)} shown · bottleneck width {width}",
        annotations=[*equations, state(0)],
        frame_names=[str(t) for t in range(len(steps))],
        slider_labels=[str(s) for s in steps],
        slider_prefix="Step: ",
        frame_duration=frame_duration,
        feature_names=["z₁" if not projected else "code axis 1", "z₂" if not projected else "code axis 2"],
        left_ranges=box,
        right_axes={"x": dict(title="training step", range=[steps[0], steps[-1]]),
                    "y": dict(title="reconstruction error", type="log",
                              range=[float(np.log10(min(errors))) - 0.1, float(np.log10(max(errors))) + 0.1])},
        equal_scale=False,
        theme=theme,
    )
    record(fig, AUTOENCODER_META_KEY, {
        "steps": steps, "reconstruction_error": errors, "bottleneck_width": int(width),
        "projection": "final principal axes" if projected else None,
    })
    return fig


__all__ = [
    "AUTOENCODER_META_KEY",
    "TSNE_META_KEY",
    "autoencoder_states",
    "build_autoencoder_figure",
    "build_tsne_figure",
    "run_tsne",
]
