"""Multi-stage snapshot observer and bounded tensor statistics for PyTorch models."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from ..neural.introspection import _require_torch
from .capture import _operation_key, _ordered_kwargs, _prepare_call, _walk_values, capture_math_graph
from .composer import build_global_math
from .depth import DepthPolicy, normalize_depth_policy
from .ir import (
    BlockSnapshot,
    MathBlock,
    MathCorpusDocument,
    MathGraph,
    MathSnapshot,
    SnapshotBook,
    TensorSnapshot,
    TensorStats,
)
from .themes import resolve_corpus_theme


@dataclass(frozen=True)
class SnapshotConfig:
    """Memory and formatting limits for captured tensor snapshots.

    Controls bounded preview element thresholds (``max_preview_elements``),
    2D matrix slice sizes (``max_matrix_dim``), equal-width ``histogram_bins``,
    and toggle flags ``capture_parameters``, ``capture_gradients``,
    ``capture_activations``, and ``capture_optimizer_state``.
    """

    max_preview_elements: int = 64
    max_matrix_dim: int = 8
    histogram_bins: int = 20
    capture_parameters: bool = True
    capture_gradients: bool = True
    capture_activations: bool = True
    capture_optimizer_state: bool = True


def _to_numpy(value: Any) -> Tuple[np.ndarray, str]:
    """Keep integer previews intact and support low-precision floating tensors."""
    if hasattr(value, "detach"):
        dtype_str = str(value.dtype).replace("torch.", "")
        tensor = value.detach().cpu()
        if tensor.is_floating_point():
            tensor = tensor.double()
        return tensor.numpy(), dtype_str
    arr = np.asarray(value)
    return arr, str(arr.dtype)


def _summarize_tensor(name: str, value: Any, config: SnapshotConfig) -> TensorSnapshot:
    """Compute exact summary statistics, compact histogram, and bounded numeric preview."""
    arr, dtype_str = _to_numpy(value)
    shape = tuple(int(d) for d in arr.shape)
    numel = int(arr.size)
    has_nan = bool(np.isnan(arr).any()) if numel else False
    has_inf = bool(np.isinf(arr).any()) if numel else False
    finite = arr[np.isfinite(arr)].astype(np.float64, copy=False)

    if finite.size:
        min_val: float | None = float(np.min(finite))
        max_val: float | None = float(np.max(finite))
        mean_val: float | None = float(np.mean(finite))
        std_val: float | None = float(np.std(finite))
        l2_val: float | None = float(np.hypot.reduce(finite)) if finite.size == numel else None
        zero_frac = float(np.mean(finite == 0.0))
        resolution = np.spacing(max(abs(min_val), abs(max_val)))
        if max_val - min_val <= resolution * config.histogram_bins:
            counts = (int(finite.size),)
            edges = (min_val - max(0.5, resolution), max_val + max(0.5, resolution))
        else:
            hist_c, hist_e = np.histogram(finite, bins=config.histogram_bins)
            counts = tuple(int(c) for c in hist_c)
            edges = tuple(float(e) for e in hist_e)
    else:
        min_val = max_val = mean_val = std_val = l2_val = None
        zero_frac = 0.0
        counts = ()
        edges = ()

    # Bounded preview
    if numel == 0:
        preview: Any = []
        preview_shape: Tuple[int, ...] = shape
        is_exact = True
    elif numel <= config.max_preview_elements:
        preview = arr.tolist()
        preview_shape = shape
        is_exact = True
    elif arr.ndim >= 2:
        sliced = arr
        while sliced.ndim > 2:
            sliced = sliced[0]
        r = min(config.max_matrix_dim, sliced.shape[0])
        c = min(config.max_matrix_dim, sliced.shape[1])
        sub = sliced[:r, :c]
        preview = np.round(sub, 5).tolist()
        preview_shape = tuple(int(d) for d in sub.shape)
        is_exact = False
    else:
        flat = arr.ravel()
        indices = np.unique(np.linspace(0, flat.size - 1, config.max_preview_elements, dtype=int))
        sub = flat[indices]
        preview = np.round(sub, 5).tolist()
        preview_shape = (int(sub.size),)
        is_exact = False

    stats = TensorStats(
        shape=shape,
        dtype=dtype_str,
        numel=numel,
        min=min_val,
        max=max_val,
        mean=mean_val,
        std=std_val,
        l2_norm=l2_val,
        zero_fraction=zero_frac,
        has_nan=has_nan,
        has_inf=has_inf,
    )
    return TensorSnapshot(
        name=name,
        stats=stats,
        histogram_counts=counts,
        histogram_edges=edges,
        preview=preview,
        preview_shape=preview_shape,
        is_exact_preview=is_exact,
    )


def _tex_matrix(values: Any, *, max_rows: int = 4, max_cols: int = 4, dec: int = 3) -> str:
    """Format a 1D or 2D numeric preview list as a compact KaTeX bmatrix."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        return f"{float(arr):.{dec}f}"
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    rows = min(max_rows, arr.shape[0])
    cols = min(max_cols, arr.shape[1])
    body = r" \\ ".join(
        " & ".join(f"{float(arr[r, c]):.{dec}f}" for c in range(cols))
        for r in range(rows)
    )
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def _numeric_substitution_tex(block: MathBlock, block_snap: BlockSnapshot) -> str | None:
    """Produce literal numeric KaTeX substitution for compact leaf blocks."""
    if not block_snap.inputs or not block_snap.outputs:
        return None
    in0 = block_snap.inputs[0]
    out0 = block_snap.outputs[0]
    if not (in0.is_exact_preview and out0.is_exact_preview):
        return None

    if block.module_type == "Linear":
        w_snap = block_snap.parameters.get("weight")
        if w_snap is None or not w_snap.is_exact_preview:
            return None
        w_shape = w_snap.stats.shape
        if len(w_shape) != 2 or w_shape[0] > 4 or w_shape[1] > 4 or in0.stats.numel > 16:
            return None
        if len(in0.stats.shape) > 2 or len(out0.stats.shape) > 2:
            return None
        x_tex = _tex_matrix(in0.preview)
        w_tex = _tex_matrix(w_snap.preview)
        y_tex = _tex_matrix(out0.preview)
        b_snap = block_snap.parameters.get("bias")
        if b_snap is not None and b_snap.is_exact_preview:
            b_tex = _tex_matrix(b_snap.preview)
            return rf"{x_tex} {w_tex}^{{\mathsf{{T}}}} + {b_tex} = {y_tex}"
        return rf"{x_tex} {w_tex}^{{\mathsf{{T}}}} = {y_tex}"

    if block.role == "activation" and in0.stats.numel <= 6 and out0.stats.numel <= 6:
        label = block.label.replace("_", r"\_")
        return rf"\operatorname{{{label}}}\!\left({_tex_matrix(in0.preview)}\right) = {_tex_matrix(out0.preview)}"

    if block.label in {"Add", "Subtract"} and len(block_snap.inputs) == 2:
        in1 = block_snap.inputs[1]
        if in1.is_exact_preview and in0.stats.numel <= 6 and in1.stats.numel <= 6:
            op_sym = "+" if block.label == "Add" else "-"
            return rf"{_tex_matrix(in0.preview)} {op_sym} {_tex_matrix(in1.preview)} = {_tex_matrix(out0.preview)}"

    if block.module_type in {"LayerNorm", "RMSNorm", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "GroupNorm"}:
        mean_v = in0.stats.mean
        std_v = in0.stats.std
        if mean_v is not None and std_v is not None:
            mode_note = ""
            if block.math and "mode" in block.math.hyperparameters:
                m_txt = str(block.math.hyperparameters["mode"]).replace("_", r"\_")
                mode_note = rf"\;\text{{[{m_txt}]}}"
            return (
                rf"\mu={mean_v:.3f},\;\sigma={std_v:.3f}:\;"
                rf"{_tex_matrix(in0.preview, max_rows=2, max_cols=4)} \longrightarrow "
                rf"{_tex_matrix(out0.preview, max_rows=2, max_cols=4)}{mode_note}"
            )

    if block.module_type in {"Softmax", "LogSoftmax"} or block.label in {"Softmax", "LogSoftmax", "softmax"}:
        if in0.stats.numel <= 6 and out0.stats.numel <= 6:
            op_name = "log\\,softmax" if "log" in (block.module_type or block.label).lower() else "softmax"
            return rf"\operatorname{{{op_name}}}\!\left({_tex_matrix(in0.preview)}\right) = {_tex_matrix(out0.preview)}"

    if block.label in {"scaled_dot_product_attention", "ScaledDotProductAttention"}:
        return (
            rf"\operatorname{{Attn}}(Q,K,V) = "
            rf"{_tex_matrix(out0.preview, max_rows=3, max_cols=4)}"
        )

    if block.role == "loss" and out0.stats.mean is not None:
        if in0.is_exact_preview and in0.stats.numel <= 6:
            label = block.label.replace("_", r"\_")
            return rf"\operatorname{{{label}}}\!\left({_tex_matrix(in0.preview)}\right) = {out0.stats.mean:.4f}"
        return rf"\mathcal{{L}} = {out0.stats.mean:.4f}"

    return None


def _verify_vjp_sanity(subject: Any, inputs: Any, input_kwargs: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Run a non-mutating autograd vs finite-difference check on small differentiable inputs."""
    torch = _require_torch()
    args, kwargs = _prepare_call(subject, inputs, input_kwargs)
    first_tensor = next(
        (t for t in args if isinstance(t, torch.Tensor) and t.is_floating_point() and t.numel() <= 32),
        None,
    )
    if first_tensor is None:
        return {"status": "skipped", "reason": "no small floating-point input tensor (numel <= 32)"}

    was_training = getattr(subject, "training", None)
    if hasattr(subject, "eval"):
        subject.eval()
    try:
        x_probe = first_tensor.detach().clone().requires_grad_(True)
        rest_args = [
            a.detach().clone() if isinstance(a, torch.Tensor) else a
            for a in args[1:]
        ]
        with torch.enable_grad():
            out = subject(x_probe, *rest_args, **dict(kwargs))
            out_t = out[0] if isinstance(out, (tuple, list)) else out
            if not isinstance(out_t, torch.Tensor) or not out_t.is_floating_point() or not out_t.requires_grad:
                return {"status": "skipped", "reason": "output is not differentiable with respect to input"}
            scalar = out_t.sum()
            grad = torch.autograd.grad(scalar, x_probe, retain_graph=False, allow_unused=True)[0]
            if grad is None:
                return {"status": "skipped", "reason": "input gradient is unused"}

        eps = 1e-3 if x_probe.dtype == torch.float32 else 1e-6
        idx = (0,) * x_probe.ndim
        x_plus = x_probe.detach().clone()
        x_minus = x_probe.detach().clone()
        x_plus[idx] += eps
        x_minus[idx] -= eps
        with torch.no_grad():
            o_plus = subject(x_plus, *rest_args, **dict(kwargs))
            o_minus = subject(x_minus, *rest_args, **dict(kwargs))
            o_plus = o_plus[0] if isinstance(o_plus, (tuple, list)) else o_plus
            o_minus = o_minus[0] if isinstance(o_minus, (tuple, list)) else o_minus
            fd = float((o_plus.sum() - o_minus.sum()).item() / (2.0 * eps))
        ag = float(grad[idx].item())
        abs_err = abs(ag - fd)
        rel_err = abs_err / max(abs(ag), abs(fd), 1e-8)
        ok = bool(math.isfinite(abs_err) and (abs_err < 1e-2 or rel_err < 5e-2))
        return {
            "status": "passed" if ok else "mismatch",
            "autograd": ag,
            "finite_diff": fd,
            "abs_error": abs_err,
            "rel_error": rel_err,
        }
    except Exception as exc:  # noqa: BLE001 - diagnostic helper never breaks capture
        return {"status": "skipped", "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        if was_training is True and hasattr(subject, "train"):
            subject.train()


class MathObserver:
    """Capture non-intrusive point-in-time photographs across train, val, and test stages."""

    def __init__(
        self,
        subject: Any,
        *,
        loss_fn: Any | None = None,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        depth: DepthPolicy | int | str | None = None,
        backend: str = "auto",
        config: SnapshotConfig | None = None,
        title: str | None = None,
    ) -> None:
        """Initialize an observer around a ``torch.nn.Module`` or PyTorch callable.

        Args:
            subject: PyTorch ``nn.Module`` or callable function to observe.
            loss_fn: Optional PyTorch loss module/callable included in the graph
                and evaluated during :meth:`snapshot` when ``targets`` are passed.
            optimizer: Optional PyTorch optimizer linked as an optimization block.
            scheduler: Optional PyTorch LR scheduler linked to the optimizer.
            depth: Initial hierarchy expansion specification passed to
                ``normalize_depth_policy``.
            backend: Graph capture backend (``"auto"``, ``"fx"``, or
                ``"dispatch"``).
            config: Optional :class:`SnapshotConfig` bounding previews/histograms.
            title: Optional document heading shown in HTML/LaTeX/Markdown exports.
        """
        _require_torch()
        self.subject = subject
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.depth_policy = normalize_depth_policy(depth)
        self.backend = backend
        self.config = config or SnapshotConfig()
        subject_label = subject.__class__.__name__ if hasattr(subject, "__class__") else "PyTorch"
        self.title = title or f"{subject_label} Mathematical Corpus"
        self._graph: MathGraph | None = None
        self._snapshots: List[MathSnapshot] = []

    @property
    def graph(self) -> MathGraph:
        """Return the captured hierarchical ``MathGraph``."""
        if self._graph is None:
            raise RuntimeError("No graph has been captured yet. Call snapshot() with inputs first.")
        return self._graph

    def _ensure_graph(self, inputs: Any, input_kwargs: Mapping[str, Any] | None, targets: Any) -> MathGraph:
        if self._graph is None:
            if inputs is None:
                raise ValueError("inputs must be provided for the first snapshot so the graph can be captured.")
            self._graph = capture_math_graph(
                self.subject,
                inputs,
                input_kwargs=input_kwargs,
                depth=self.depth_policy,
                backend=self.backend,
                loss_fn=self.loss_fn,
                targets=targets,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
            )
        return self._graph

    def snapshot(
        self,
        tag: str,
        *,
        stage: str = "train",
        step: int | None = None,
        epoch: int | None = None,
        inputs: Any = None,
        input_kwargs: Mapping[str, Any] | None = None,
        targets: Any = None,
        loss: Any = None,
        metrics: Mapping[str, Any] | None = None,
        capture_grads: bool = False,
        run_forward: bool = True,
        verify_vjp: bool = False,
    ) -> MathSnapshot:
        """Capture a point-in-time mathematical photograph without mutating model state.

        Args:
            tag: Human-readable identifier (e.g., ``"init"``, ``"step_100"``,
                ``"val_best"``).
            stage: Lifecycle stage label such as ``"init"``, ``"train"``,
                ``"val"``, or ``"test"``.
            step: Optional integer optimization step.
            epoch: Optional integer epoch index.
            inputs: Example/batch positional input(s) evaluated under ``torch.no_grad``
                to record live activations on every traced block.
            input_kwargs: Optional keyword inputs passed alongside ``inputs``.
            targets: Optional ground-truth targets used to evaluate ``loss_fn``
                and populate the loss node snapshot.
            loss: Optional explicit scalar loss override if already computed.
            metrics: Optional dictionary of scalar evaluation metrics.
            capture_grads: Whether to record non-``None`` parameter gradients
                attached at the moment of capture.
            run_forward: Set ``False`` to record only parameter/gradient/loss
                state without running an extra forward observation pass.
            verify_vjp: When ``True``, run a non-mutating autograd vs
                finite-difference sanity check on small floating-point inputs.

        Returns:
            Newly captured :class:`MathSnapshot` appended to the observer.
        """
        torch = _require_torch()
        from torch.overrides import TorchFunctionMode

        graph = self._ensure_graph(inputs, input_kwargs, targets)
        is_module = isinstance(self.subject, torch.nn.Module)
        block_map = graph.block_map()

        # Index graph blocks by (op_target, call_index) for live activation attachment
        module_blocks: Dict[Tuple[str, int], MathBlock] = {}
        op_blocks: Dict[Tuple[str, int], MathBlock] = {}
        for blk in graph.blocks:
            if blk.op in {"call_module", "module"} and blk.target:
                module_blocks[(blk.target, blk.call_index)] = blk
            elif blk.kind == "tensor_op" and blk.target:
                op_blocks[(_operation_key(blk.target), blk.call_index)] = blk

        captured_io: Dict[str, Tuple[Tuple[TensorSnapshot, ...], Tuple[TensorSnapshot, ...]]] = {}
        computed_loss: float | None = None
        forward_output: Any = None

        if run_forward and inputs is not None and self.config.capture_activations:
            args, kwargs = _prepare_call(self.subject, inputs, input_kwargs)

            # Capture input node snapshots
            in_tensors = [
                v
                for _p, v in (*_walk_values(args, "args"), *_walk_values(kwargs, "kwargs"))
                if isinstance(v, torch.Tensor)
            ]
            for idx, in_id in enumerate(graph.input_ids):
                if idx < len(in_tensors):
                    snap = _summarize_tensor(f"input_{idx}", in_tensors[idx], self.config)
                    captured_io[in_id] = ((), (snap,))

            hooks = []
            mod_calls: Dict[str, int] = defaultdict(int)
            op_calls: Dict[str, int] = defaultdict(int)
            inside_leaf = [0]
            in_internal = [False]

            if is_module:
                submods = dict(self.subject.named_modules())
                # If root itself is hooked as <root>
                if any(k[0] == "<root>" for k in module_blocks):
                    submods["<root>"] = self.subject

                for (q_name, _cidx), blk in module_blocks.items():
                    mod = submods.get(q_name)
                    if mod is None:
                        continue

                    def make_obs_hooks(path_key: str):
                        def pre_h(_m, _a, _kw):
                            mod_calls[path_key] += 1
                            c_idx = mod_calls[path_key]
                            target_blk = module_blocks.get((path_key, c_idx))
                            if target_blk is not None and not target_blk.children_ids:
                                inside_leaf[0] += 1

                        def post_h(_m, m_args, m_kwargs, output):
                            c_idx = mod_calls[path_key]
                            target_blk = module_blocks.get((path_key, c_idx))
                            if target_blk is None:
                                return
                            if not target_blk.children_ids:
                                inside_leaf[0] = max(0, inside_leaf[0] - 1)
                            in_internal[0] = True
                            try:
                                in_ts = [
                                    v
                                    for _p, v in (*_walk_values(m_args, "args"), *_walk_values(m_kwargs, "kwargs"))
                                    if isinstance(v, torch.Tensor) and not isinstance(v, torch.nn.Parameter)
                                ]
                                out_ts = [
                                    v
                                    for _p, v in _walk_values(output, "output")
                                    if isinstance(v, torch.Tensor) and not isinstance(v, torch.nn.Parameter)
                                ]
                                in_snaps = tuple(
                                    _summarize_tensor(f"in_{i}", t, self.config) for i, t in enumerate(in_ts)
                                )
                                out_snaps = tuple(
                                    _summarize_tensor(f"out_{i}", t, self.config) for i, t in enumerate(out_ts)
                                )
                                captured_io[target_blk.id] = (in_snaps, out_snaps)
                            finally:
                                in_internal[0] = False

                        return pre_h, post_h

                    # Register once per unique module path
                for q_name in sorted({k[0] for k in module_blocks}):
                    mod = submods.get(q_name)
                    if mod is None:
                        continue
                    pre_h, post_h = make_obs_hooks(q_name)
                    hooks.append(mod.register_forward_pre_hook(pre_h, with_kwargs=True))
                    hooks.append(mod.register_forward_hook(post_h, with_kwargs=True))

            snap_config = self.config

            class _SnapshotOpMode(TorchFunctionMode):
                def __torch_function__(self, func, types, f_args=(), f_kwargs=None):
                    f_kwargs = f_kwargs or {}
                    if in_internal[0]:
                        return func(*f_args, **f_kwargs)
                    in_internal[0] = True
                    try:
                        res = func(*f_args, **f_kwargs)
                    finally:
                        in_internal[0] = False
                    if inside_leaf[0] > 0:
                        return res
                    in_internal[0] = True
                    try:
                        name_str = getattr(func, "__qualname__", getattr(func, "__name__", str(func)))
                        target_name = _operation_key(name_str)
                        op_calls[target_name] += 1
                        blk = op_blocks.get((target_name, op_calls[target_name]))
                        if blk is not None:
                            f_kwargs = _ordered_kwargs(name_str, f_kwargs)
                            in_ts = [
                                v
                                for _p, v in (*_walk_values(f_args, "args"), *_walk_values(f_kwargs, "kwargs"))
                                if isinstance(v, torch.Tensor) and not isinstance(v, torch.nn.Parameter)
                            ]
                            out_ts = [
                                v
                                for _p, v in _walk_values(res, "out")
                                if isinstance(v, torch.Tensor) and not isinstance(v, torch.nn.Parameter)
                            ]
                            captured_io[blk.id] = (
                                tuple(_summarize_tensor(f"in_{i}", t, snap_config) for i, t in enumerate(in_ts)),
                                tuple(_summarize_tensor(f"out_{i}", t, snap_config) for i, t in enumerate(out_ts)),
                            )
                    finally:
                        in_internal[0] = False
                    return res

            modes = {m: m.training for m in self.subject.modules()} if is_module else {}
            try:
                if is_module:
                    self.subject.eval()
                with torch.no_grad():
                    if op_blocks:
                        with _SnapshotOpMode():
                            forward_output = self.subject(*args, **kwargs)
                    else:
                        forward_output = self.subject(*args, **kwargs)
            finally:
                for h in hooks:
                    h.remove()
                for module, training in modes.items():
                    module.training = training

            # Root and output node snapshots
            out_ts = [v for _p, v in _walk_values(forward_output, "output") if isinstance(v, torch.Tensor)]
            in_snaps_root = tuple(_summarize_tensor(f"in_{i}", t, self.config) for i, t in enumerate(in_tensors))
            out_snaps_root = tuple(_summarize_tensor(f"out_{i}", t, self.config) for i, t in enumerate(out_ts))
            captured_io[graph.root_id] = (in_snaps_root, out_snaps_root)
            for out_id in graph.output_ids:
                captured_io[out_id] = (out_snaps_root, out_snaps_root)

            # Loss value if loss_fn and targets are given
            if loss is None and self.loss_fn is not None and targets is not None:
                try:
                    with torch.no_grad():
                        pred_val = forward_output[0] if isinstance(forward_output, (tuple, list)) else forward_output
                        t_prepared = (
                            targets.to(device=pred_val.device)
                            if hasattr(targets, "to")
                            else torch.as_tensor(targets, device=pred_val.device)
                        )
                        loss_tensor = self.loss_fn(pred_val, t_prepared)
                        if isinstance(loss_tensor, torch.Tensor) and loss_tensor.ndim == 0:
                            computed_loss = float(loss_tensor.detach().cpu().item())
                        if "training_loss" in block_map and isinstance(loss_tensor, torch.Tensor):
                            captured_io["training_loss"] = (
                                (*out_snaps_root[:1], _summarize_tensor("target", t_prepared, self.config)),
                                (_summarize_tensor("loss", loss_tensor, self.config),),
                            )
                except Exception:
                    pass

        # Resolve scalar loss
        loss_scalar = computed_loss
        if loss is not None:
            if hasattr(loss, "detach"):
                if loss.ndim == 0:
                    loss_scalar = float(loss.detach().cpu().item())
                elif "training_loss" in block_map:
                    captured_io["training_loss"] = ((), (_summarize_tensor("loss", loss, self.config),))
            else:
                loss_scalar = float(loss)
        if loss_scalar is not None and not math.isfinite(loss_scalar):
            loss_scalar = None

        if (
            loss_scalar is not None
            and "training_loss" in block_map
            and "training_loss" not in captured_io
            and self.config.capture_activations
        ):
            captured_io["training_loss"] = (
                (),  # Supplied loss may precede the reevaluated forward pass.
                (_summarize_tensor("loss", np.asarray(loss_scalar, dtype=float), self.config),),
            )

        # Capture parameters & gradients per block without mutating anything
        mod_lookup = dict(self.subject.named_modules()) if is_module else {}
        block_snapshots: Dict[str, BlockSnapshot] = {}
        for blk in graph.blocks:
            in_snaps, out_snaps = captured_io.get(blk.id, ((), ()))
            param_snaps: Dict[str, TensorSnapshot] = {}
            grad_snaps: Dict[str, TensorSnapshot] = {}

            target_mod = None
            if blk.id == graph.root_id and is_module:
                target_mod = self.subject
            elif blk.target == "<root>" and is_module:
                target_mod = self.subject
            elif blk.target in mod_lookup:
                target_mod = mod_lookup[blk.target]

            if target_mod is not None and blk.parameters:
                recurse_flag = blk.id == graph.root_id or not blk.children_ids
                for p_name, param in target_mod.named_parameters(recurse=recurse_flag):
                    if self.config.capture_parameters:
                        param_snaps[p_name] = _summarize_tensor(p_name, param, self.config)
                    if self.config.capture_gradients and capture_grads and param.grad is not None:
                        grad_snaps[p_name] = _summarize_tensor(f"grad:{p_name}", param.grad, self.config)
                for b_name, buf in target_mod.named_buffers(recurse=recurse_flag):
                    if self.config.capture_parameters:
                        param_snaps[b_name] = _summarize_tensor(b_name, buf, self.config)

            if not (in_snaps or out_snaps or param_snaps or grad_snaps):
                continue

            partial_snap = BlockSnapshot(
                block_id=blk.id,
                inputs=in_snaps,
                outputs=out_snaps,
                parameters=param_snaps,
                gradients=grad_snaps,
            )
            num_tex = _numeric_substitution_tex(blk, partial_snap)
            block_snapshots[blk.id] = BlockSnapshot(
                block_id=blk.id,
                inputs=in_snaps,
                outputs=out_snaps,
                parameters=param_snaps,
                gradients=grad_snaps,
                numeric_substitution_tex=num_tex,
            )

        # Optimizer learning rates & state norms
        lrs: List[float] = []
        opt_state_norms: Dict[str, Dict[str, float]] = {}
        if self.optimizer is not None:
            for grp in getattr(self.optimizer, "param_groups", []):
                if "lr" in grp:
                    lrs.append(float(grp["lr"]))
            if self.config.capture_optimizer_state and is_module:
                p_names = {id(p): name for name, p in self.subject.named_parameters()}
                for param, state in getattr(self.optimizer, "state", {}).items():
                    pname = p_names.get(id(param), f"param_{len(opt_state_norms)}")
                    entry: Dict[str, float] = {}
                    for s_key, s_val in state.items():
                        if hasattr(s_val, "detach"):
                            entry[str(s_key)] = float(torch.linalg.vector_norm(s_val.detach().double()).cpu().item())
                        elif isinstance(s_val, (int, float)):
                            entry[str(s_key)] = float(s_val)
                    if entry:
                        opt_state_norms[pname] = entry

        clean_metrics: Dict[str, float] = {}
        for k, v in (metrics or {}).items():
            val = float(v.detach().cpu().item()) if hasattr(v, "detach") else float(v)
            if math.isfinite(val):
                clean_metrics[str(k)] = val

        vjp_info = (
            _verify_vjp_sanity(self.subject, inputs, input_kwargs)
            if verify_vjp and inputs is not None
            else None
        )
        snap_metadata: Dict[str, Any] = {
            "activation_mode": "eval" if is_module and forward_output is not None else None,
            "loss_source": "provided" if loss is not None else (
                "reevaluated" if "training_loss" in captured_io else None
            ),
        }
        if vjp_info is not None:
            snap_metadata["vjp_verification"] = vjp_info

        snap_id = f"snap_{len(self._snapshots)}_{tag}"
        snap = MathSnapshot(
            id=snap_id,
            tag=tag,
            stage=stage,
            step=int(step) if step is not None else None,
            epoch=int(epoch) if epoch is not None else None,
            loss=loss_scalar,
            metrics=clean_metrics,
            optimizer_lr=lrs,
            optimizer_state_norms=opt_state_norms,
            blocks=block_snapshots,
            metadata=snap_metadata,
        )
        self._snapshots.append(snap)
        return snap

    def to_document(self, *, title: str | None = None, theme: str = "davinci") -> MathCorpusDocument:
        """Assemble the immutable ``MathCorpusDocument`` from captured graph and snapshots.

        Args:
            title: Optional title overriding the observer default.
            theme: Default Mlektic design skin for HTML rendering (defaults to
                ``"davinci"``).

        Returns:
            Complete :class:`MathCorpusDocument` ready for export or serialization.
        """
        resolved_theme = resolve_corpus_theme(theme)
        graph = self.graph
        initial_expanded = self.depth_policy.initial_expanded_ids(graph)
        global_math = build_global_math(
            graph,
            loss_fn=self.loss_fn,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
        )
        return MathCorpusDocument(
            title=title or self.title,
            graph=graph,
            initial_expanded_ids=initial_expanded,
            depth_policy=self.depth_policy.to_dict(),
            snapshots=SnapshotBook(snapshots=tuple(self._snapshots)),
            global_math=global_math,
            theme=resolved_theme,
        )

    def export_html(self, path: str | Path, *, title: str | None = None, theme: str = "davinci") -> Path:
        """Export the interactive HTML mathematical corpus report."""
        from .exporter import export_corpus_html

        return export_corpus_html(self.to_document(title=title, theme=theme), path, theme=theme)

    def display_html(self, *, title: str | None = None, theme: str = "davinci", height: int = 760):
        """Return an isolated IPython HTML iframe wrapper for notebooks."""
        from .exporter import display_corpus_html

        return display_corpus_html(self.to_document(title=title, theme=theme), theme=theme, height=height)

    def export_latex(
        self,
        path: str | Path | None = None,
        *,
        expanded_ids: Iterable[str] | None = None,
        snapshot_id: str | None = None,
        title: str | None = None,
    ) -> str | Path:
        """Export the visible mathematical corpus to LaTeX."""
        from .exporter import export_corpus_latex

        return export_corpus_latex(
            self.to_document(title=title),
            path,
            expanded_ids=expanded_ids,
            snapshot_id=snapshot_id,
        )

    def export_markdown(
        self,
        path: str | Path | None = None,
        *,
        expanded_ids: Iterable[str] | None = None,
        snapshot_id: str | None = None,
        title: str | None = None,
    ) -> str | Path:
        """Export the visible mathematical corpus to Markdown."""
        from .exporter import export_corpus_markdown

        return export_corpus_markdown(
            self.to_document(title=title),
            path,
            expanded_ids=expanded_ids,
            snapshot_id=snapshot_id,
        )

    def export_json(self, path: str | Path | None = None, *, title: str | None = None) -> str | Path:
        """Export the serialized ``MathCorpusDocument`` JSON."""
        from .exporter import export_corpus_json

        return export_corpus_json(self.to_document(title=title), path)


def capture_snapshot(
    subject: Any,
    inputs: Any,
    *,
    tag: str = "snapshot",
    stage: str = "eval",
    step: int | None = None,
    epoch: int | None = None,
    input_kwargs: Mapping[str, Any] | None = None,
    targets: Any = None,
    loss_fn: Any | None = None,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    depth: DepthPolicy | int | str | None = None,
    backend: str = "auto",
    config: SnapshotConfig | None = None,
    title: str | None = None,
    theme: str = "davinci",
    verify_vjp: bool = False,
) -> MathCorpusDocument:
    """Capture a one-shot mathematical corpus document with a single snapshot.

    Args:
        subject: PyTorch ``nn.Module`` or callable to inspect.
        inputs: Example positional input(s) for graph tracing and live forward
            observation.
        tag: Snapshot label stored in the resulting :class:`SnapshotBook`.
        stage: Lifecycle stage label (e.g., ``"init"``, ``"train"``, ``"eval"``).
        step: Optional training step index.
        epoch: Optional training epoch index.
        input_kwargs: Optional keyword inputs for ``subject``.
        targets: Optional ground-truth targets for ``loss_fn`` evaluation.
        loss_fn: Optional PyTorch loss module/callable.
        optimizer: Optional PyTorch optimizer.
        scheduler: Optional PyTorch LR scheduler.
        depth: Initial expansion granularity (:class:`DepthPolicy`, ``int``,
            ``"all"``, or ``"leaves"``).
        backend: Tracing backend (``"auto"``, ``"fx"``, or ``"dispatch"``).
        config: Optional :class:`SnapshotConfig` bounding previews/histograms.
        title: Optional document heading.
        theme: Default Mlektic skin name (defaults to ``"davinci"``).
        verify_vjp: When ``True``, run a non-mutating autograd vs
            finite-difference sanity check on small floating-point inputs.

    Returns:
        :class:`MathCorpusDocument` containing the graph and captured snapshot.
    """
    resolved_theme = resolve_corpus_theme(theme)
    observer = MathObserver(
        subject,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        depth=depth,
        backend=backend,
        config=config,
        title=title,
    )
    observer.snapshot(
        tag,
        stage=stage,
        step=step,
        epoch=epoch,
        inputs=inputs,
        input_kwargs=input_kwargs,
        targets=targets,
        capture_grads=True,
        verify_vjp=verify_vjp,
    )
    return observer.to_document(title=title, theme=resolved_theme)


def build_math_corpus(
    subject: Any,
    inputs: Any,
    *,
    input_kwargs: Mapping[str, Any] | None = None,
    depth: DepthPolicy | int | str | None = None,
    backend: str = "auto",
    loss_fn: Any | None = None,
    targets: Any = None,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    include_snapshot: bool = True,
    snapshot_tag: str = "current",
    snapshot_stage: str = "eval",
    config: SnapshotConfig | None = None,
    title: str | None = None,
    theme: str = "davinci",
    verify_vjp: bool = False,
) -> MathCorpusDocument:
    """Build a complete ``MathCorpusDocument`` for any PyTorch model or function.

    Args:
        subject: PyTorch ``nn.Module`` or callable to analyze.
        inputs: Example positional input(s) for tracing and shape propagation.
        input_kwargs: Optional keyword inputs for ``subject``.
        depth: Hierarchy depth policy (:class:`DepthPolicy`, ``int``, ``"all"``,
            or ``"leaves"``).
        backend: Tracing backend (``"auto"``, ``"fx"``, or ``"dispatch"``).
        loss_fn: Optional loss module/callable appended as an objective node.
        targets: Optional target tensor/batch paired with ``loss_fn``.
        optimizer: Optional optimizer appended as an optimization rule node.
        scheduler: Optional LR scheduler attached to the optimizer node.
        include_snapshot: If ``True``, executes a forward observation pass to
            attach numerical tensor statistics, histograms, and previews.
        snapshot_tag: Label for the snapshot when ``include_snapshot=True``.
        snapshot_stage: Stage string for the snapshot when ``include_snapshot=True``.
        config: Optional :class:`SnapshotConfig`.
        title: Optional document title.
        theme: Default Mlektic skin name (defaults to ``"davinci"``).
        verify_vjp: When ``True``, run a non-mutating autograd vs
            finite-difference sanity check on small floating-point inputs.

    Returns:
        Complete :class:`MathCorpusDocument`.
    """
    resolved_theme = resolve_corpus_theme(theme)
    if include_snapshot:
        return capture_snapshot(
            subject,
            inputs,
            tag=snapshot_tag,
            stage=snapshot_stage,
            input_kwargs=input_kwargs,
            targets=targets,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            depth=depth,
            backend=backend,
            config=config,
            title=title,
            theme=resolved_theme,
            verify_vjp=verify_vjp,
        )

    policy = normalize_depth_policy(depth)
    graph = capture_math_graph(
        subject,
        inputs,
        input_kwargs=input_kwargs,
        depth=policy,
        backend=backend,
        loss_fn=loss_fn,
        targets=targets,
        optimizer=optimizer,
        scheduler=scheduler,
    )
    subject_label = subject.__class__.__name__ if hasattr(subject, "__class__") else "PyTorch"
    return MathCorpusDocument(
        title=title or f"{subject_label} Mathematical Corpus",
        graph=graph,
        initial_expanded_ids=policy.initial_expanded_ids(graph),
        depth_policy=policy.to_dict(),
        snapshots=SnapshotBook(),
        global_math=build_global_math(graph, loss_fn=loss_fn, optimizer=optimizer, scheduler=scheduler),
        theme=resolved_theme,
    )


def snapshots_from_recorder(
    model: Any,
    input_sample: Any,
    history: Mapping[str, Any],
    *,
    steps: Sequence[int] | None = None,
    depth: DepthPolicy | int | str | None = None,
    config: SnapshotConfig | None = None,
    title: str | None = None,
    theme: str = "davinci",
) -> MathCorpusDocument:
    """Convert a ``TorchTrainingRecorder`` history payload into a multi-snapshot ``MathCorpusDocument``.

    Temporarily replays recorded parameter, buffer, and gradient tensors onto
    *model* under ``torch.no_grad`` to capture live activations at up to 5
    evenly spaced steps (or custom *steps*), then restores original weights.

    Args:
        model: ``torch.nn.Module`` matching the parameter names in *history*.
        input_sample: Representative input batch evaluated at each selected step.
        history: Dictionary emitted by Mlektic's ``TorchTrainingRecorder`` with
            ``steps``, ``parameters``, optional ``gradients`` / ``buffers``,
            ``loss``, and ``metrics``.
        steps: Optional explicit step values or frame indices to include.
        depth: Initial expansion granularity for the HTML viewer.
        config: Optional :class:`SnapshotConfig`.
        title: Optional corpus report title.
        theme: Default Mlektic skin name (defaults to ``"davinci"``).

    Returns:
        Snapshots of complete states with optional gradient tensors and norms.

    Raises:
        ValueError: If steps or required model state are missing or incompatible.
    """
    resolved_theme = resolve_corpus_theme(theme)
    torch = _require_torch()
    recorded_steps = [int(s) for s in history.get("steps", [])]
    if not recorded_steps:
        raise ValueError("history contains no recorded steps.")

    if steps is None:
        if len(recorded_steps) <= 5:
            selected_indices = list(range(len(recorded_steps)))
        else:
            selected_indices = sorted(
                {int(idx) for idx in np.linspace(0, len(recorded_steps) - 1, 5, dtype=int)}
            )
    else:
        step_to_idx = {step_val: idx for idx, step_val in enumerate(recorded_steps)}
        selected_indices = []
        for s in steps:
            if s in step_to_idx:
                selected_indices.append(step_to_idx[s])
            elif 0 <= s < len(recorded_steps):
                selected_indices.append(s)
            elif s < 0 and -len(recorded_steps) <= s:
                selected_indices.append(len(recorded_steps) + s)
        if not selected_indices:
            raise ValueError("None of the requested steps matched history.")

    observer = MathObserver(
        model,
        depth=depth,
        config=config,
        title=title or f"{model.__class__.__name__} Training Corpus",
    )

    orig_params = {name: p.detach().clone() for name, p in model.named_parameters()}
    orig_buffers = {name: b.detach().clone() for name, b in model.named_buffers()}
    orig_grads = {
        name: p.grad
        for name, p in model.named_parameters()
    }

    recorded_params = history.get("parameters", {})
    recorded_buffers = history.get("buffers", {})
    recorded_grads = history.get("gradients", {})
    recorded_norms = history.get("gradient_norms", {})
    semantics = history.get("frame_semantics", [])
    for kind, series, expected in (
        ("parameters", recorded_params, orig_params),
        ("buffers", recorded_buffers, orig_buffers),
        ("gradients", recorded_grads, orig_params),
        ("gradient_norms", recorded_norms, orig_params),
    ):
        unknown = set(series) - set(expected)
        if unknown:
            raise ValueError(f"Unknown {kind} in history: {sorted(unknown)}")

    def frame_tensor(series, name, frame, ref, *, required=True):
        values = series.get(name, ())
        if frame < len(values) and values[frame] is not None:
            value = torch.as_tensor(values[frame], dtype=ref.dtype, device=ref.device)
            if value.shape == ref.shape:
                return value
        if required:
            raise ValueError(f"Missing or incompatible state for {name} at frame {frame}")
        return None

    recorded_loss = history.get("loss", [])
    recorded_metrics = history.get("metrics", {})

    try:
        for pos, frame_idx in enumerate(selected_indices):
            availability = {}
            norms = {}
            with torch.no_grad():
                for name, param in model.named_parameters():
                    param.grad = None
                    param.copy_(frame_tensor(recorded_params, name, frame_idx, param))
                    grad = frame_tensor(recorded_grads, name, frame_idx, param, required=False)
                    series = recorded_norms.get(name, ())
                    if frame_idx < len(series):
                        norm = float(series[frame_idx])
                        if math.isfinite(norm):
                            norms[name] = norm
                        elif math.isnan(norm) and grad is not None and not torch.count_nonzero(grad):
                            # Recorder pads absent gradients with zeros and a NaN norm.
                            grad = None
                    param.grad = grad
                    availability[name] = grad is not None
                for name, buf in model.named_buffers():
                    buf.copy_(frame_tensor(recorded_buffers, name, frame_idx, buf))

            step_val = recorded_steps[frame_idx]
            stage = "init" if frame_idx == 0 else ("final" if frame_idx == len(recorded_steps) - 1 else "train")
            tag = f"{stage}_step_{step_val}" if pos not in {0, len(selected_indices) - 1} else f"{stage}"
            loss_val = recorded_loss[frame_idx] if frame_idx < len(recorded_loss) else None
            frame_metrics = {
                m_name: float(m_vals[frame_idx])
                for m_name, m_vals in recorded_metrics.items()
                if frame_idx < len(m_vals) and math.isfinite(float(m_vals[frame_idx]))
            }
            snap = observer.snapshot(
                tag,
                stage=stage,
                step=step_val,
                inputs=input_sample,
                loss=loss_val,
                metrics=frame_metrics,
                capture_grads=True,
                run_forward=True,
            )
            snap.metadata.update(
                frame_semantics=dict(semantics[frame_idx]) if frame_idx < len(semantics) else {},
                loss_source="recorded" if snap.loss is not None else None,
                gradient_available=availability,
                gradient_norms=norms,
            )
    finally:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in orig_params:
                    param.copy_(orig_params[name])
                param.grad = orig_grads.get(name)
            for name, buf in model.named_buffers():
                if name in orig_buffers:
                    buf.copy_(orig_buffers[name])

    return observer.to_document(title=title, theme=resolved_theme)


__all__ = [
    "MathObserver",
    "SnapshotConfig",
    "build_math_corpus",
    "capture_snapshot",
    "snapshots_from_recorder",
]
