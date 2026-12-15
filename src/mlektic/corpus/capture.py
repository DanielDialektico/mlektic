"""Universal hierarchical PyTorch graph capture engine."""

from __future__ import annotations

import inspect
import threading
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

import numpy as np

from ..neural.introspection import _require_torch
from .composer import compose_block_math
from .corpus import CORPUS_REGISTRY, build_domain_map
from .depth import DepthPolicy, normalize_depth_policy
from .ir import (
    CaptureProvenance,
    MathBlock,
    MathEdge,
    MathGraph,
    MathSpec,
    ParameterMeta,
    TensorMeta,
)

_COMPOUND_PRIMITIVE_NAMES = frozenset(
    {
        "MultiheadAttention",
        "TransformerEncoderLayer",
        "TransformerDecoderLayer",
        "TransformerEncoder",
        "TransformerDecoder",
        "Transformer",
        "LSTM",
        "GRU",
        "RNN",
    }
)

_IGNORED_TORCH_FUNCS = frozenset(
    {
        "__get__",
        "__repr__",
        "__str__",
        "__format__",
        "__len__",
        "__bool__",
        "__hash__",
        "__eq__",
        "__ne__",
        "dim",
        "ndimension",
        "size",
        "numel",
        "element_size",
        "is_floating_point",
        "is_complex",
        "is_contiguous",
        "contiguous",
        "detach",
        "clone",
        "to",
        "type",
        "cpu",
        "cuda",
        "item",
        "tolist",
        "numpy",
        "requires_grad_",
        "zero_",
        "fill_",
        "copy_",
    }
)


class _ScopeState(threading.local):
    """Thread-local active capture hooks and user math scopes."""

    def __init__(self) -> None:
        super().__init__()
        self.sessions: List[Any] = []
        self.active_scopes: List[Dict[str, Any]] = []


_STATE = _ScopeState()


@contextmanager
def math_scope(
    name: str,
    *,
    role: str = "scope",
    formula: str | None = None,
    backward: str | None = None,
    description: str | None = None,
) -> Iterator[None]:
    """Group PyTorch operations inside a named mathematical block during capture.

    Works inside both ``torch.nn.Module.forward`` and plain PyTorch functions.
    When no corpus capture is active, this context manager has negligible cost.
    """
    scope_info = {
        "name": name,
        "role": role,
        "formula": formula,
        "backward": backward,
        "description": description,
    }
    session = _STATE.sessions[-1] if _STATE.sessions else None
    if session is not None and hasattr(session, "enter_scope"):
        token = session.enter_scope(scope_info)
        try:
            yield
        finally:
            session.exit_scope(token)
    else:
        _STATE.active_scopes.append(scope_info)
        try:
            yield
        finally:
            _STATE.active_scopes.pop()


def _escape_tex_text(text: str) -> str:
    r"""Escape characters that break KaTeX inside ``\text{...}``."""
    return (
        str(text)
        .replace("\\", r"\textbackslash ")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("&", r"\&")
    )


def _is_compound_primitive(module: Any) -> bool:
    return (
        module.__class__.__module__.startswith("torch.nn")
        and module.__class__.__name__ in _COMPOUND_PRIMITIVE_NAMES
    )


def _walk_values(value: Any, path: str = "value") -> Iterable[Tuple[str, Any]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _walk_values(item, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _walk_values(item, f"{path}.{index}")
    else:
        yield path, value


def _model_device_dtype(subject: Any) -> Tuple[Any | None, Any | None]:
    if not hasattr(subject, "parameters"):
        return None, None
    parameter = next(subject.parameters(), None)
    if parameter is None:
        return None, None
    return parameter.device, parameter.dtype if parameter.is_floating_point() else None


def _prepare_value(value: Any, *, device: Any | None, floating_dtype: Any | None) -> Any:
    torch = _require_torch()
    if isinstance(value, Mapping):
        return value.__class__(
            (key, _prepare_value(item, device=device, floating_dtype=floating_dtype))
            for key, item in value.items()
        )
    if isinstance(value, tuple):
        return tuple(_prepare_value(item, device=device, floating_dtype=floating_dtype) for item in value)
    if isinstance(value, list):
        return [_prepare_value(item, device=device, floating_dtype=floating_dtype) for item in value]
    if isinstance(value, np.ndarray):
        value = torch.as_tensor(value)
    if isinstance(value, torch.Tensor):
        kwargs: Dict[str, Any] = {}
        if device is not None:
            kwargs["device"] = device
        if value.is_floating_point() and floating_dtype is not None:
            kwargs["dtype"] = floating_dtype
        return value.to(**kwargs) if kwargs else value
    return value


def _prepare_call(subject: Any, inputs: Any, input_kwargs: Mapping[str, Any] | None) -> Tuple[tuple, dict]:
    device, floating_dtype = _model_device_dtype(subject)
    positional = inputs if isinstance(inputs, tuple) else (inputs,)
    args = tuple(_prepare_value(value, device=device, floating_dtype=floating_dtype) for value in positional)
    kwargs = {
        key: _prepare_value(value, device=device, floating_dtype=floating_dtype)
        for key, value in dict(input_kwargs or {}).items()
    }
    return args, kwargs


def _tensor_meta(value: Any) -> TensorMeta | None:
    torch = _require_torch()
    if not isinstance(value, torch.Tensor):
        return None
    return TensorMeta(
        shape=tuple(int(dim) for dim in value.shape),
        dtype=str(value.dtype).replace("torch.", ""),
        device=str(value.device),
        requires_grad=bool(value.requires_grad),
    )


def _tensor_metas(value: Any) -> Tuple[TensorMeta, ...]:
    return tuple(
        meta
        for _path, item in _walk_values(value)
        if (meta := _tensor_meta(item)) is not None
    )


def _parameter_metas(module: Any, *, recurse: bool = False) -> Tuple[ParameterMeta, ...]:
    if not hasattr(module, "named_parameters"):
        return ()
    specs: List[ParameterMeta] = []
    for name, param in module.named_parameters(recurse=recurse):
        specs.append(
            ParameterMeta(
                name=name,
                shape=tuple(int(d) for d in param.shape),
                dtype=str(param.dtype).replace("torch.", ""),
                trainable=bool(param.requires_grad),
                kind="parameter",
                numel=int(param.numel()),
            )
        )
    for name, buf in module.named_buffers(recurse=recurse):
        specs.append(
            ParameterMeta(
                name=name,
                shape=tuple(int(d) for d in buf.shape),
                dtype=str(buf.dtype).replace("torch.", ""),
                trainable=False,
                kind="buffer",
                numel=int(buf.numel()),
            )
        )
    return tuple(specs)


def _parameter_aliases(model: Any) -> Dict[str, str]:
    canonical = {id(p): name for name, p in model.named_parameters()}
    return {name: canonical[id(p)] for name, p in model.named_parameters(remove_duplicate=False)}


def _operation_options(target, args, kwargs):
    """Retain scalar arguments needed by functional formulas on both backends."""
    names = {
        "scaled_dot_product_attention": ("query", "key", "value", "attn_mask", "dropout_p", "is_causal"),
        "dropout": ("input", "p", "training"),
        "batch_norm": ("input", "running_mean", "running_var", "weight", "bias", "training"),
        "gelu": ("input", "approximate"),
        "leaky_relu": ("input", "negative_slope"),
        "cat": ("tensors", "dim"),
        "stack": ("tensors", "dim"),
        "softmax": ("input", "dim"),
        "log_softmax": ("input", "dim"),
    }
    op = target.split(".")[-1]
    if op in {"concat", "concatenate"}:
        op = "cat"
    opts = dict(zip(names.get(op, ()), args))
    if op in {"linear", "conv1d", "conv2d", "conv3d"}:
        bias = kwargs.get("bias", args[2] if len(args) > 2 else None)
        opts["has_bias"] = bias is not None
    opts.update(kwargs)
    return {k: v for k, v in opts.items() if isinstance(v, (int, float, bool, str))}


def _ordered_kwargs(target, kwargs):
    """Semantic operand order does not depend on the caller's keyword order."""
    op = target.rsplit(".", 1)[-1]
    if op in {"add", "sub", "mul", "div", "truediv", "pow", "matmul"}:
        names = ("input", "other", "exponent")
    elif op == "scaled_dot_product_attention":
        names = ("query", "key", "value", "attn_mask")
    else:
        return kwargs
    return {**{k: kwargs[k] for k in names if k in kwargs}, **kwargs}


def _literal_ports(target, args, kwargs):
    """Scalar operands occupy slots between tensor edges, unlike op options."""
    if target.split(".")[-1] not in {"add", "sub", "mul", "div", "truediv", "pow", "__rsub__", "__rtruediv__"}:
        return {}
    values = [*args, *(kwargs[k] for k in ("input", "other") if k in kwargs)]
    return {str(i): v for i, v in enumerate(values[:2]) if isinstance(v, (int, float))}


def _operation_key(target: str) -> str:
    """Unify FX operator names and equivalent live TorchFunctionMode calls."""
    name = target.rsplit(".", 1)[-1]
    return {"truediv": "div", "__truediv__": "div", "concat": "cat", "concatenate": "cat"}.get(name, name)


def _target_name(target: Any) -> str:
    if isinstance(target, str):
        return target
    module = getattr(target, "__module__", "")
    name = getattr(target, "__qualname__", getattr(target, "__name__", str(target)))
    return f"{module}.{name}" if module else name


def _meta_specs(meta: Any) -> Tuple[TensorMeta, ...]:
    if meta is None:
        return ()
    if hasattr(meta, "shape") and hasattr(meta, "dtype"):
        shape = tuple(int(v) if isinstance(v, int) else str(v) for v in meta.shape)
        return (
            TensorMeta(
                shape=shape,
                dtype=str(meta.dtype).replace("torch.", ""),
                device=None,
                requires_grad=bool(getattr(meta, "requires_grad", False)),
            ),
        )
    if isinstance(meta, Mapping):
        return tuple(spec for value in meta.values() for spec in _meta_specs(value))
    if isinstance(meta, (tuple, list)):
        return tuple(spec for value in meta for spec in _meta_specs(value))
    return ()


def _fx_dependencies(value: Any) -> Iterable[Any]:
    torch = _require_torch()
    node_type = torch.fx.Node
    if isinstance(value, node_type):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _fx_dependencies(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _fx_dependencies(item)


def _finalize_composite_blocks(
    blocks_by_id: Dict[str, MathBlock],
    children_map: Dict[str, List[str]],
    edges: Sequence[MathEdge],
    input_ids: Sequence[str],
    output_ids: Sequence[str],
    provenance: CaptureProvenance,
    warnings: Sequence[str],
    root_id: str,
) -> MathGraph:
    """Attach children lists, infer boundary tensor specs, and compose composite MathSpecs."""
    # Update children_ids on every block
    updated: Dict[str, MathBlock] = {}
    for bid, block in blocks_by_id.items():
        children_ids = tuple(children_map.get(bid, ()))
        updated[bid] = MathBlock(
            id=block.id,
            name=block.name,
            qualified_name=block.qualified_name,
            kind=block.kind,
            role=block.role,
            label=block.label,
            parent_id=block.parent_id,
            children_ids=children_ids,
            depth=block.depth,
            call_index=block.call_index,
            op=block.op,
            target=block.target,
            module_type=block.module_type,
            inputs=block.inputs,
            outputs=block.outputs,
            parameters=block.parameters,
            math=block.math,
            metadata=dict(block.metadata),
        )

    # Bottom-up boundary shape inference for composite blocks missing inputs/outputs
    ordered_by_depth = sorted(updated.values(), key=lambda b: b.depth, reverse=True)
    for block in ordered_by_depth:
        if not block.children_ids:
            continue
        inferred_in = block.inputs
        inferred_out = block.outputs
        descendant_set = set()
        stack = list(block.children_ids)
        while stack:
            cid = stack.pop()
            if cid in descendant_set or cid not in updated:
                continue
            descendant_set.add(cid)
            stack.extend(updated[cid].children_ids)

        if not inferred_in:
            boundary_in: List[TensorMeta] = []
            for edge in edges:
                if edge.target in descendant_set and edge.source not in descendant_set and edge.tensor is not None:
                    boundary_in.append(edge.tensor)
            if not boundary_in:
                first_child = updated.get(block.children_ids[0])
                if first_child and first_child.inputs:
                    boundary_in = list(first_child.inputs)
            inferred_in = tuple(boundary_in)

        if not inferred_out:
            boundary_out: List[TensorMeta] = []
            for edge in edges:
                if edge.source in descendant_set and edge.target not in descendant_set and edge.tensor is not None:
                    boundary_out.append(edge.tensor)
            if not boundary_out:
                last_child = updated.get(block.children_ids[-1])
                if last_child and last_child.outputs:
                    boundary_out = list(last_child.outputs)
            inferred_out = tuple(boundary_out)

        updated[block.id] = MathBlock(
            id=block.id,
            name=block.name,
            qualified_name=block.qualified_name,
            kind=block.kind,
            role=block.role,
            label=block.label,
            parent_id=block.parent_id,
            children_ids=block.children_ids,
            depth=block.depth,
            call_index=block.call_index,
            op=block.op,
            target=block.target,
            module_type=block.module_type,
            inputs=inferred_in,
            outputs=inferred_out,
            parameters=block.parameters,
            math=block.math,
            metadata=block.metadata,
        )

    temp_graph = MathGraph(
        root_id=root_id,
        blocks=tuple(updated.values()),
        edges=tuple(edges),
        input_ids=tuple(input_ids),
        output_ids=tuple(output_ids),
        provenance=provenance,
        warnings=tuple(warnings),
    )

    # Compose math for composite blocks bottom-up (unless they already have specialized/scope math)
    for block in ordered_by_depth:
        if not block.children_ids:
            continue
        if block.math is not None and block.math.math_status in {"specialized", "exact"}:
            continue
        composed = compose_block_math(updated[block.id], temp_graph)
        updated[block.id] = MathBlock(
            id=block.id,
            name=block.name,
            qualified_name=block.qualified_name,
            kind=block.kind,
            role=block.role,
            label=block.label,
            parent_id=block.parent_id,
            children_ids=block.children_ids,
            depth=block.depth,
            call_index=block.call_index,
            op=block.op,
            target=block.target,
            module_type=block.module_type,
            inputs=block.inputs,
            outputs=block.outputs,
            parameters=block.parameters,
            math=composed,
            metadata=block.metadata,
        )
        temp_graph = MathGraph(
            root_id=root_id,
            blocks=tuple(updated.values()),
            edges=tuple(edges),
            input_ids=tuple(input_ids),
            output_ids=tuple(output_ids),
            provenance=provenance,
            warnings=tuple(warnings),
        )

    return temp_graph


def _attach_training_blocks(
    graph: MathGraph,
    *,
    subject_outputs: Any,
    loss_fn: Any | None,
    targets: Any | None,
    optimizer: Any | None,
    scheduler: Any | None,
) -> MathGraph:
    """Attach optional loss, optimizer, and scheduler blocks to *graph*."""
    if loss_fn is None and optimizer is None and scheduler is None:
        return graph

    blocks = list(graph.blocks)
    edges = list(graph.edges)
    out_ids = list(graph.output_ids)
    anchor_id = out_ids[0] if out_ids else graph.root_id
    anchor_block = graph.block_map().get(anchor_id)
    pred_metas = anchor_block.outputs if anchor_block and anchor_block.outputs else _tensor_metas(subject_outputs)

    if loss_fn is not None:
        loss_outputs: Tuple[TensorMeta, ...] = ()
        if targets is not None and subject_outputs is not None:
            torch = _require_torch()
            try:
                with torch.no_grad():
                    pred = subject_outputs[0] if isinstance(subject_outputs, (tuple, list)) else subject_outputs
                    if isinstance(pred, torch.Tensor):
                        if isinstance(targets, torch.Tensor):
                            targets = targets.to(pred.device)
                        elif isinstance(targets, (np.ndarray, list, int, float)):
                            targets = torch.as_tensor(targets, device=pred.device)
                    loss_val = loss_fn(pred, targets)
                    if isinstance(loss_val, torch.Tensor):
                        loss_outputs = (_tensor_meta(loss_val),)
            except Exception:
                # A custom objective may require additional training-only inputs.
                pass
        target_metas = _tensor_metas(targets) if targets is not None else ()
        loss_inputs = (*pred_metas[:1], *target_metas)
        role, label, spec = CORPUS_REGISTRY.describe_loss(loss_fn, inputs=loss_inputs, outputs=loss_outputs)
        loss_id = "training_loss"
        blocks.append(
            MathBlock(
                id=loss_id,
                name="loss",
                qualified_name="training.loss",
                kind="loss",
                role=role,
                label=label,
                parent_id=None,
                children_ids=(),
                depth=0,
                op="loss",
                target=label,
                module_type=loss_fn.__class__.__name__,
                inputs=loss_inputs,
                outputs=loss_outputs,
                math=spec,
            )
        )
        edges.append(
            MathEdge(
                id=f"{anchor_id}->{loss_id}",
                source=anchor_id,
                target=loss_id,
                kind="data",
                tensor=pred_metas[0] if pred_metas else None,
            )
        )
        anchor_id = loss_id

    if optimizer is not None:
        role, label, spec = CORPUS_REGISTRY.describe_optimizer(optimizer)
        opt_id = "training_optimizer"
        blocks.append(
            MathBlock(
                id=opt_id,
                name="optimizer",
                qualified_name="training.optimizer",
                kind="optimizer",
                role=role,
                label=label,
                parent_id=None,
                children_ids=(),
                depth=0,
                op="optimizer",
                target=label,
                module_type=optimizer.__class__.__name__,
                math=spec,
            )
        )
        edges.append(
            MathEdge(
                id=f"{anchor_id}->{opt_id}",
                source=anchor_id,
                target=opt_id,
                kind="optimization",
                label="gradients",
            )
        )
        if scheduler is not None:
            s_role, s_label, s_spec = CORPUS_REGISTRY.describe_scheduler(scheduler)
            sched_id = "training_scheduler"
            blocks.append(
                MathBlock(
                    id=sched_id,
                    name="scheduler",
                    qualified_name="training.scheduler",
                    kind="scheduler",
                    role=s_role,
                    label=s_label,
                    parent_id=None,
                    children_ids=(),
                    depth=0,
                    op="scheduler",
                    target=s_label,
                    module_type=scheduler.__class__.__name__,
                    math=s_spec,
                )
            )
            edges.append(
                MathEdge(
                    id=f"{sched_id}->{opt_id}",
                    source=sched_id,
                    target=opt_id,
                    kind="optimization",
                    label="lr schedule",
                )
            )

    return MathGraph(
        root_id=graph.root_id,
        blocks=tuple(blocks),
        edges=tuple(edges),
        input_ids=graph.input_ids,
        output_ids=graph.output_ids,
        provenance=graph.provenance,
        warnings=graph.warnings,
        schema_version=graph.schema_version,
    )


def _capture_hierarchical_fx(
    model: Any,
    args: tuple,
    kwargs: dict,
    policy: DepthPolicy,
) -> Tuple[MathGraph, Any]:
    """Capture hierarchical module and functional graph using a depth-aware ``torch.fx.Tracer``."""
    torch = _require_torch()
    from torch.fx import GraphModule, Tracer
    from torch.fx.passes.shape_prop import ShapeProp

    class _DepthAwareTracer(Tracer):
        def is_leaf_module(self, m: Any, module_qualified_name: str) -> bool:
            if not module_qualified_name:
                return False
            depth = module_qualified_name.count(".") + 1
            has_children = any(True for _ in m.children())
            is_primitive = (not has_children) or _is_compound_primitive(m)
            return not policy.should_trace_into(
                module_qualified_name,
                m.__class__.__name__,
                depth,
                is_primitive,
            )

        def create_node(self, kind, target, args, kwargs, name=None, type_expr=None):
            node = super().create_node(kind, target, args, kwargs, name=name, type_expr=type_expr)
            if _STATE.active_scopes:
                node.meta["mlektic_scope_stack"] = tuple(dict(s) for s in _STATE.active_scopes)
            return node

    modes = {m: m.training for m in model.modules()}
    try:
        model.eval()
        tracer = _DepthAwareTracer()
        fx_graph = tracer.trace(model)
        traced = GraphModule(model, fx_graph)
        signature = inspect.signature(traced.forward)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        prop_values: List[Any] = []
        for name, param in signature.parameters.items():
            val = bound.arguments[name]
            if param.kind is inspect.Parameter.VAR_POSITIONAL:
                prop_values.extend(val)
            elif param.kind is inspect.Parameter.VAR_KEYWORD:
                prop_values.extend(val.values())
            else:
                prop_values.append(val)
        ShapeProp(traced).propagate(*prop_values)
        with torch.no_grad():
            sample_output = model(*args, **kwargs)
    finally:
        for module, training in modes.items():
            module.training = training

    root_id = "root"
    blocks_by_id: Dict[str, MathBlock] = {
        root_id: MathBlock(
            id=root_id,
            name=model.__class__.__name__,
            qualified_name=model.__class__.__name__,
            kind="root",
            role="module",
            label=model.__class__.__name__,
            parent_id=None,
            children_ids=(),
            depth=0,
            op="root",
            target=model.__class__.__name__,
            module_type=model.__class__.__name__,
            parameters=_parameter_metas(model, recurse=True),
            metadata={"parameter_aliases": _parameter_aliases(model)},
        )
    }
    children_map: Dict[str, List[str]] = defaultdict(list)
    edges: List[MathEdge] = []
    input_ids: List[str] = []
    output_ids: List[str] = []
    call_counts: Dict[Any, int] = defaultdict(int)
    container_by_path: Dict[str, str] = {}
    scope_by_key: Dict[Tuple[str, ...], str] = {}
    fx_to_block_id: Dict[str, str] = {}
    leaf_call_module_targets: set[str] = {
        str(node.target) for node in traced.graph.nodes if node.op == "call_module"
    }

    def ensure_container(module_path: str, parent_id: str, depth: int) -> str:
        if module_path in container_by_path:
            return container_by_path[module_path]
        submod = model.get_submodule(module_path)
        block_id = f"mod_{module_path.replace('.', '__')}"
        container_by_path[module_path] = block_id
        short_name = module_path.rsplit(".", 1)[-1]
        blocks_by_id[block_id] = MathBlock(
            id=block_id,
            name=short_name,
            qualified_name=module_path,
            kind="module",
            role="module",
            label=submod.__class__.__name__,
            parent_id=parent_id,
            children_ids=(),
            depth=depth,
            op="module",
            target=module_path,
            module_type=submod.__class__.__name__,
            parameters=_parameter_metas(submod),
        )
        children_map[parent_id].append(block_id)
        return block_id

    def ensure_scope(scope_stack: Sequence[Mapping[str, Any]], parent_id: str, base_depth: int) -> Tuple[str, int]:
        curr_parent = parent_id
        curr_depth = base_depth
        prefix: List[str] = [parent_id]
        for entry in scope_stack:
            s_name = str(entry["name"])
            prefix.append(s_name)
            key = tuple(prefix)
            if key not in scope_by_key:
                sid = f"scope_{len(scope_by_key)}_{s_name.replace(' ', '_')}"
                scope_by_key[key] = sid
                spec = None
                if entry.get("formula"):
                    spec = MathSpec(
                        domain_map=r"\mathcal{X} \longrightarrow \mathcal{Y}",
                        symbolic=str(entry["formula"]),
                        instantiated=str(entry["formula"]),
                        backward=str(entry.get("backward") or r"\text{Chain rule through scope}"),
                        math_status="specialized",
                        notes=(str(entry["description"]),) if entry.get("description") else (),
                    )
                blocks_by_id[sid] = MathBlock(
                    id=sid,
                    name=s_name,
                    qualified_name=s_name,
                    kind="scope",
                    role=str(entry.get("role", "scope")),
                    label=s_name,
                    parent_id=curr_parent,
                    children_ids=(),
                    depth=curr_depth,
                    op="scope",
                    target=s_name,
                    math=spec,
                )
                children_map[curr_parent].append(sid)
            curr_parent = scope_by_key[key]
            curr_depth += 1
        return curr_parent, curr_depth

    for fx_node in traced.graph.nodes:
        target = _target_name(fx_node.target)
        out_specs = _meta_specs(fx_node.meta.get("tensor_meta"))
        ordered_kwargs = _ordered_kwargs(target, fx_node.kwargs)
        dependencies = [*_fx_dependencies(fx_node.args), *_fx_dependencies(ordered_kwargs)]
        in_specs = tuple(
            spec
            for dep in dependencies
            for spec in _meta_specs(dep.meta.get("tensor_meta"))
        )

        if fx_node.op == "placeholder":
            bid = fx_node.name
            input_ids.append(bid)
            fx_to_block_id[fx_node.name] = bid
            blocks_by_id[bid] = MathBlock(
                id=bid,
                name=str(fx_node.target),
                qualified_name=f"input.{fx_node.target}",
                kind="input",
                role="input",
                label=f"Input ({fx_node.target})",
                parent_id=None,
                children_ids=(),
                depth=0,
                op="placeholder",
                target=target,
                outputs=out_specs,
                math=MathSpec(
                    domain_map=build_domain_map((), out_specs),
                    symbolic=r"\mathbf{x}",
                    instantiated=rf"\mathbf{{x}} = \text{{{_escape_tex_text(str(fx_node.target))}}}",
                    backward=r"\text{Model input boundary}",
                    math_status="exact",
                ),
            )
            continue

        if fx_node.op == "output":
            bid = fx_node.name
            output_ids.append(bid)
            fx_to_block_id[fx_node.name] = bid
            blocks_by_id[bid] = MathBlock(
                id=bid,
                name="output",
                qualified_name="output",
                kind="output",
                role="output",
                label="Output",
                parent_id=None,
                children_ids=(),
                depth=0,
                op="output",
                target="output",
                inputs=in_specs,
                outputs=in_specs,
                math=MathSpec(
                    domain_map=build_domain_map(in_specs, in_specs),
                    symbolic=r"\hat{\mathbf{y}} = f_\Theta(\mathbf{x})",
                    instantiated=r"\hat{\mathbf{y}} = f_\Theta(\mathbf{x})",
                    backward=r"\nabla_{\hat{\mathbf{y}}}\mathcal{L}\text{ enters here}",
                    math_status="exact",
                ),
            )
            for port, dep in enumerate(dependencies):
                dep_id = fx_to_block_id.get(dep.name, dep.name)
                dep_specs = _meta_specs(dep.meta.get("tensor_meta"))
                edges.append(
                    MathEdge(
                        id=f"e_{len(edges)}",
                        source=dep_id,
                        target=bid,
                        target_port=port,
                        tensor=dep_specs[0] if dep_specs else None,
                    )
                )
            continue

        # Reconstruct parent container chain from nn_module_stack
        raw_stack = fx_node.meta.get("nn_module_stack") or {}
        stack_paths: List[str] = []
        if isinstance(raw_stack, Mapping):
            for entry_key, entry_val in raw_stack.items():
                mod_path = entry_val[0] if isinstance(entry_val, tuple) and entry_val else str(entry_key)
                if mod_path and mod_path != "<root>":
                    stack_paths.append(str(mod_path))

        if fx_node.op == "call_module":
            mod_target = str(fx_node.target)
            parent_paths = [p for p in stack_paths if p != mod_target and p not in leaf_call_module_targets]
        else:
            parent_paths = [p for p in stack_paths if p not in leaf_call_module_targets]

        parent_id = root_id
        depth = 1
        for path in parent_paths:
            parent_id = ensure_container(path, parent_id, depth)
            depth += 1

        scope_stack = fx_node.meta.get("mlektic_scope_stack") or ()
        if scope_stack:
            parent_id, depth = ensure_scope(scope_stack, parent_id, depth)

        call_key = (fx_node.op, target) if fx_node.op in {"get_attr", "call_module"} else _operation_key(target)
        call_counts[call_key] += 1
        call_index = call_counts[call_key]

        if fx_node.op == "call_module":
            module_path = str(fx_node.target)
            submod = traced.get_submodule(module_path)
            role, label, math_spec = CORPUS_REGISTRY.describe_module(
                submod,
                training=False,
                inputs=in_specs,
                outputs=out_specs,
                call_index=call_index,
            )
            bid = fx_node.name
            fx_to_block_id[fx_node.name] = bid
            blocks_by_id[bid] = MathBlock(
                id=bid,
                name=module_path.rsplit(".", 1)[-1],
                qualified_name=module_path if call_index == 1 else f"{module_path}#{call_index}",
                kind="module",
                role=role,
                label=label,
                parent_id=parent_id,
                children_ids=(),
                depth=depth,
                call_index=call_index,
                op="call_module",
                target=module_path,
                module_type=submod.__class__.__name__,
                inputs=in_specs,
                outputs=out_specs,
                parameters=_parameter_metas(submod, recurse=True),
                math=math_spec,
            )
            children_map[parent_id].append(bid)
        elif fx_node.op == "get_attr":
            bid = fx_node.name
            fx_to_block_id[fx_node.name] = bid
            blocks_by_id[bid] = MathBlock(
                id=bid,
                name=str(fx_node.target),
                qualified_name=str(fx_node.target),
                kind="tensor_op",
                role="parameter",
                label=f"Attr ({fx_node.target})",
                parent_id=parent_id,
                children_ids=(),
                depth=depth,
                call_index=call_index,
                op="get_attr",
                target=target,
                outputs=out_specs,
                math=MathSpec(
                    domain_map=build_domain_map((), out_specs),
                    symbolic=r"\theta \in \operatorname{state}(f_\Theta)",
                    instantiated=rf"\text{{{_escape_tex_text(str(fx_node.target))}}}",
                    backward=r"\text{Parameter or buffer tensor reference}",
                    math_status="exact",
                ),
            )
            children_map[parent_id].append(bid)
        else:
            role, label, math_spec = CORPUS_REGISTRY.describe_operation(
                target,
                hyperparameters=_operation_options(target, fx_node.args, fx_node.kwargs),
                inputs=in_specs,
                outputs=out_specs,
                call_index=call_index,
            )
            bid = fx_node.name
            fx_to_block_id[fx_node.name] = bid
            prefix = parent_paths[-1] if parent_paths else ""
            q_name = f"{prefix}.{fx_node.name}" if prefix else fx_node.name
            blocks_by_id[bid] = MathBlock(
                id=bid,
                name=fx_node.name,
                qualified_name=q_name,
                kind="tensor_op",
                role=role,
                label=label,
                parent_id=parent_id,
                children_ids=(),
                depth=depth,
                call_index=call_index,
                op=fx_node.op,
                metadata={"literal_ports": _literal_ports(target, fx_node.args, fx_node.kwargs)},
                target=target,
                inputs=in_specs,
                outputs=out_specs,
                math=math_spec,
            )
            children_map[parent_id].append(bid)

        for port, dep in enumerate(dependencies):
            dep_id = fx_to_block_id.get(dep.name, dep.name)
            dep_specs = _meta_specs(dep.meta.get("tensor_meta"))
            edges.append(
                MathEdge(
                    id=f"e_{len(edges)}",
                    source=dep_id,
                    target=bid,
                    target_port=port,
                    tensor=dep_specs[0] if dep_specs else None,
                )
            )

    provenance = CaptureProvenance(
        backend="torch.fx",
        kind="hierarchical-symbolic",
        subject_name=model.__class__.__name__,
        torch_version=str(torch.__version__),
        max_capture_depth=policy.max_capture_depth,
        exact_for_input=True,
        includes_functional_ops=True,
        includes_dynamic_control_flow=False,
        notes=("Captured full module hierarchy and functional operations via depth-aware torch.fx tracing.",),
    )
    return (
        _finalize_composite_blocks(
            blocks_by_id,
            children_map,
            edges,
            input_ids,
            output_ids,
            provenance,
            warnings=(),
            root_id=root_id,
        ),
        sample_output,
    )


class _DispatchSession:
    """Capture nested modules, math_scopes, and TorchFunctionMode tensor ops dynamically."""

    def __init__(self, subject: Any, policy: DepthPolicy, *, is_module: bool) -> None:
        self.subject = subject
        self.policy = policy
        self.is_module = is_module
        self.root_id = "root"
        subject_name = subject.__class__.__name__ if is_module else getattr(subject, "__name__", "pytorch_fn")
        self.blocks_by_id: Dict[str, MathBlock] = {
            self.root_id: MathBlock(
                id=self.root_id,
                name=subject_name,
                qualified_name=subject_name,
                kind="root" if is_module else "function",
                role="module" if is_module else "function",
                label=subject_name,
                parent_id=None,
                children_ids=(),
                depth=0,
                op="root",
                target=subject_name,
                module_type=subject.__class__.__name__ if is_module else None,
                parameters=_parameter_metas(subject, recurse=True) if is_module else (),
                metadata={"parameter_aliases": _parameter_aliases(subject)} if is_module else {},
            )
        }
        self.children_map: Dict[str, List[str]] = defaultdict(list)
        self.edges: List[MathEdge] = []
        self.input_ids: List[str] = []
        self.output_ids: List[str] = []
        self.scope_stack: List[str] = [self.root_id]
        self.inside_leaf_depth: int = 0
        self.in_internal: bool = False
        self.producer_by_id: Dict[int, Tuple[str, int]] = {}
        self.keepalive: List[Any] = []
        self.call_counts: Dict[Any, int] = defaultdict(int)
        self._node_seq = 0

    def next_id(self, prefix: str) -> str:
        self._node_seq += 1
        return f"{prefix}_{self._node_seq}"

    def register_inputs(self, args: tuple, kwargs: dict) -> None:
        torch = _require_torch()
        for idx, (path, val) in enumerate((*_walk_values(args, "args"), *_walk_values(kwargs, "kwargs"))):
            if not isinstance(val, torch.Tensor):
                continue
            self.keepalive.append(val)
            meta = _tensor_meta(val)
            bid = f"input_{idx}"
            self.input_ids.append(bid)
            self.blocks_by_id[bid] = MathBlock(
                id=bid,
                name=path,
                qualified_name=f"input.{path}",
                kind="input",
                role="input",
                label=f"Input ({path})",
                parent_id=None,
                children_ids=(),
                depth=0,
                op="input",
                target=path,
                outputs=(meta,) if meta else (),
                math=MathSpec(
                    domain_map=build_domain_map((), (meta,) if meta else ()),
                    symbolic=r"\mathbf{x}",
                    instantiated=rf"\mathbf{{x}} = \text{{{path}}}",
                    backward=r"\text{Input boundary}",
                    math_status="exact",
                ),
            )
            self.producer_by_id[id(val)] = (bid, 0)

    def enter_scope(self, scope_info: Mapping[str, Any]) -> Tuple[str, str]:
        parent_id = self.scope_stack[-1]
        depth = len(self.scope_stack)
        s_name = str(scope_info["name"])
        sid = self.next_id("scope")
        spec = None
        if scope_info.get("formula"):
            spec = MathSpec(
                domain_map=r"\mathcal{X} \longrightarrow \mathcal{Y}",
                symbolic=str(scope_info["formula"]),
                instantiated=str(scope_info["formula"]),
                backward=str(scope_info.get("backward") or r"\text{Chain rule through scope}"),
                math_status="specialized",
                notes=(str(scope_info["description"]),) if scope_info.get("description") else (),
            )
        parent_q = self.blocks_by_id[parent_id].qualified_name
        q_name = f"{parent_q}.{s_name}" if parent_id != self.root_id else s_name
        self.blocks_by_id[sid] = MathBlock(
            id=sid,
            name=s_name,
            qualified_name=q_name,
            kind="scope",
            role=str(scope_info.get("role", "scope")),
            label=s_name,
            parent_id=parent_id,
            children_ids=(),
            depth=depth,
            op="scope",
            target=s_name,
            math=spec,
        )
        self.children_map[parent_id].append(sid)
        self.scope_stack.append(sid)
        return (sid, parent_id)

    def exit_scope(self, token: Tuple[str, str]) -> None:
        sid, _parent_id = token
        if self.scope_stack and self.scope_stack[-1] == sid:
            self.scope_stack.pop()

    def _connect_inputs(self, target_id: str, values: Iterable[Any]) -> Tuple[TensorMeta, ...]:
        torch = _require_torch()
        metas: List[TensorMeta] = []
        port = 0
        for _p, val in values:
            if not isinstance(val, torch.Tensor):
                continue
            if isinstance(val, torch.nn.Parameter):
                continue
            meta = _tensor_meta(val)
            if meta is not None:
                metas.append(meta)
            prod = self.producer_by_id.get(id(val))
            if prod is not None:
                self.edges.append(
                    MathEdge(
                        id=f"e_{len(self.edges)}",
                        source=prod[0],
                        target=target_id,
                        source_port=prod[1],
                        target_port=port,
                        tensor=meta,
                    )
                )
            port += 1
        return tuple(metas)

    def record_tensor_op(self, func: Any, args: tuple, kwargs: dict, result: Any) -> None:
        torch = _require_torch()
        if self.inside_leaf_depth > 0:
            return
        func_name = getattr(func, "__name__", str(func))
        if func_name in _IGNORED_TORCH_FUNCS:
            return

        out_tensors = [
            item
            for _p, item in _walk_values(result, "out")
            if isinstance(item, torch.Tensor) and not isinstance(item, torch.nn.Parameter)
        ]
        if not out_tensors:
            return

        kwargs = _ordered_kwargs(_target_name(func), kwargs)
        in_items = [*_walk_values(args, "args"), *_walk_values(kwargs, "kwargs")]
        in_tensors = [
            item
            for _p, item in in_items
            if isinstance(item, torch.Tensor) and not isinstance(item, torch.nn.Parameter)
        ]
        if not in_tensors and len(self.scope_stack) <= 1 and self.is_module:
            return

        parent_id = self.scope_stack[-1]
        depth = len(self.scope_stack)
        target = _target_name(func)
        op_key = ("op", _operation_key(target))
        self.call_counts[op_key] += 1
        call_index = self.call_counts[op_key]
        bid = self.next_id("op")

        in_metas = self._connect_inputs(bid, in_items)
        out_metas = tuple(m for t in out_tensors if (m := _tensor_meta(t)) is not None)
        role, label, math_spec = CORPUS_REGISTRY.describe_operation(
            target,
            hyperparameters=_operation_options(target, args, kwargs),
            inputs=in_metas,
            outputs=out_metas,
            call_index=call_index,
        )
        parent_q = self.blocks_by_id[parent_id].qualified_name
        q_name = f"{parent_q}.{func_name}_{call_index}" if parent_id != self.root_id else f"{func_name}_{call_index}"
        self.blocks_by_id[bid] = MathBlock(
            id=bid,
            name=func_name,
            qualified_name=q_name,
            kind="tensor_op",
            role=role,
            label=label,
            parent_id=parent_id,
            children_ids=(),
            depth=depth,
            call_index=call_index,
            op="call_function",
            metadata={"literal_ports": _literal_ports(target, args, kwargs)},
            target=target,
            inputs=in_metas,
            outputs=out_metas,
            math=math_spec,
        )
        self.children_map[parent_id].append(bid)
        for port, t in enumerate(out_tensors):
            self.keepalive.append(t)
            self.producer_by_id[id(t)] = (bid, port)

    def finalize_output(self, output: Any) -> None:
        torch = _require_torch()
        out_items = list(_walk_values(output, "output"))
        out_tensors = [item for _p, item in out_items if isinstance(item, torch.Tensor)]
        out_metas = tuple(m for t in out_tensors if (m := _tensor_meta(t)) is not None)
        oid = "output"
        self.output_ids.append(oid)
        self.blocks_by_id[oid] = MathBlock(
            id=oid,
            name="output",
            qualified_name="output",
            kind="output",
            role="output",
            label="Output",
            parent_id=None,
            children_ids=(),
            depth=0,
            op="output",
            target="output",
            inputs=out_metas,
            outputs=out_metas,
            math=MathSpec(
                domain_map=build_domain_map(out_metas, out_metas),
                symbolic=r"\hat{\mathbf{y}} = f_\Theta(\mathbf{x})",
                instantiated=r"\hat{\mathbf{y}} = f_\Theta(\mathbf{x})",
                backward=r"\nabla_{\hat{\mathbf{y}}}\mathcal{L}\text{ enters here}",
                math_status="exact",
            ),
        )
        for port, t in enumerate(out_tensors):
            prod = self.producer_by_id.get(id(t))
            if prod is not None:
                self.edges.append(
                    MathEdge(
                        id=f"e_{len(self.edges)}",
                        source=prod[0],
                        target=oid,
                        source_port=prod[1],
                        target_port=port,
                        tensor=_tensor_meta(t),
                    )
                )


def _capture_dispatch(
    subject: Any,
    args: tuple,
    kwargs: dict,
    policy: DepthPolicy,
    *,
    is_module: bool,
    fx_error: Exception | None = None,
) -> Tuple[MathGraph, Any]:
    """Capture hierarchical execution via submodule hooks + ``TorchFunctionMode``."""
    torch = _require_torch()
    from torch.overrides import TorchFunctionMode

    session = _DispatchSession(subject, policy, is_module=is_module)
    session.register_inputs(args, kwargs)

    class _CorpusMode(TorchFunctionMode):
        def __torch_function__(self, func, types, f_args=(), f_kwargs=None):
            f_kwargs = f_kwargs or {}
            if session.in_internal:
                return func(*f_args, **f_kwargs)
            session.in_internal = True
            try:
                result = func(*f_args, **f_kwargs)
            finally:
                session.in_internal = False
            session.in_internal = True
            try:
                session.record_tensor_op(func, f_args, f_kwargs, result)
            finally:
                session.in_internal = False
            return result

    hooks = []
    active_module_frames: Dict[int, List[Tuple[str, bool, Tuple[TensorMeta, ...]]]] = defaultdict(list)

    if is_module:
        is_root_leaf_prim = subject.__class__.__module__.startswith("torch.nn") and (
            not list(subject.children()) or _is_compound_primitive(subject)
        )
        modules_to_hook = (
            [("<root>", subject)]
            if is_root_leaf_prim
            else [(q_name, mod) for q_name, mod in subject.named_modules() if q_name]
        )
        for qual_name, module in modules_to_hook:

            def make_hooks(q_name: str, mod_ref: Any):
                depth_val = 1 if q_name == "<root>" else q_name.count(".") + 1
                has_children = any(True for _ in mod_ref.children())
                is_prim = (not has_children) or _is_compound_primitive(mod_ref)
                treat_as_leaf = not policy.should_trace_into(
                    q_name, mod_ref.__class__.__name__, depth_val, is_prim
                )

                def pre_hook(mod: Any, m_args: tuple, m_kwargs: dict) -> None:
                    session.in_internal = True
                    try:
                        parent_id = session.scope_stack[-1]
                        depth = len(session.scope_stack)
                        session.call_counts[q_name] += 1
                        c_idx = session.call_counts[q_name]
                        bid = session.next_id("mod")
                        in_items = [*_walk_values(m_args, "args"), *_walk_values(m_kwargs, "kwargs")]
                        in_metas = (
                            session._connect_inputs(bid, in_items)
                            if treat_as_leaf
                            else tuple(
                                m
                                for _p, v in in_items
                                if isinstance(v, torch.Tensor)
                                and not isinstance(v, torch.nn.Parameter)
                                and (m := _tensor_meta(v)) is not None
                            )
                        )
                        session.blocks_by_id[bid] = MathBlock(
                            id=bid,
                            name=q_name.rsplit(".", 1)[-1],
                            qualified_name=q_name if c_idx == 1 else f"{q_name}#{c_idx}",
                            kind="module",
                            role="module",
                            label=mod.__class__.__name__,
                            parent_id=parent_id,
                            children_ids=(),
                            depth=depth,
                            call_index=c_idx,
                            op="call_module",
                            target=q_name,
                            module_type=mod.__class__.__name__,
                            inputs=in_metas,
                            parameters=_parameter_metas(mod, recurse=treat_as_leaf),
                        )
                        session.children_map[parent_id].append(bid)
                        session.scope_stack.append(bid)
                        if treat_as_leaf:
                            session.inside_leaf_depth += 1
                        active_module_frames[id(mod)].append((bid, treat_as_leaf, in_metas))
                    finally:
                        session.in_internal = False

                def post_hook(mod: Any, _m_args: tuple, _m_kwargs: dict, output: Any) -> None:
                    session.in_internal = True
                    try:
                        stack = active_module_frames.get(id(mod))
                        if not stack:
                            return
                        bid, was_leaf, in_metas = stack.pop()
                        if session.scope_stack and session.scope_stack[-1] == bid:
                            session.scope_stack.pop()
                        if was_leaf:
                            session.inside_leaf_depth = max(0, session.inside_leaf_depth - 1)
                        out_tensors = [
                            v
                            for _p, v in _walk_values(output, "output")
                            if isinstance(v, torch.Tensor) and not isinstance(v, torch.nn.Parameter)
                        ]
                        out_metas = tuple(m for t in out_tensors if (m := _tensor_meta(t)) is not None)
                        blk = session.blocks_by_id[bid]
                        if was_leaf:
                            role, label, spec = CORPUS_REGISTRY.describe_module(
                                mod, inputs=in_metas, outputs=out_metas, call_index=blk.call_index
                            )
                            for port, t in enumerate(out_tensors):
                                session.keepalive.append(t)
                                session.producer_by_id[id(t)] = (bid, port)
                        else:
                            role, label, spec = blk.role, blk.label, blk.math
                            for port, t in enumerate(out_tensors):
                                session.keepalive.append(t)
                                if id(t) not in session.producer_by_id:
                                    session.producer_by_id[id(t)] = (bid, port)

                        session.blocks_by_id[bid] = MathBlock(
                            id=blk.id,
                            name=blk.name,
                            qualified_name=blk.qualified_name,
                            kind=blk.kind,
                            role=role,
                            label=label,
                            parent_id=blk.parent_id,
                            children_ids=blk.children_ids,
                            depth=blk.depth,
                            call_index=blk.call_index,
                            op=blk.op,
                            target=blk.target,
                            module_type=blk.module_type,
                            inputs=in_metas,
                            outputs=out_metas,
                            parameters=blk.parameters,
                            math=spec,
                            metadata=blk.metadata,
                        )
                    finally:
                        session.in_internal = False

                return pre_hook, post_hook

            pre_h, post_h = make_hooks(qual_name, module)
            hooks.append(module.register_forward_pre_hook(pre_h, with_kwargs=True))
            hooks.append(module.register_forward_hook(post_h, with_kwargs=True))

    _STATE.sessions.append(session)
    modes = {m: m.training for m in subject.modules()} if is_module else {}
    try:
        if is_module:
            subject.eval()
        with torch.no_grad():
            with _CorpusMode():
                output = subject(*args, **kwargs)
    finally:
        _STATE.sessions.pop()
        for h in hooks:
            h.remove()
        if is_module:
            for module, training in modes.items():
                module.training = training

    session.finalize_output(output)
    notes = ["Captured live execution via TorchFunctionMode and hierarchical module hooks."]
    warnings: List[str] = []
    if fx_error is not None:
        notes.append(f"torch.fx fallback reason: {type(fx_error).__name__}: {fx_error}")
        warnings.append("Dynamic control flow or non-traceable construct fell back to live dispatch capture.")

    provenance = CaptureProvenance(
        backend="torch-dispatch",
        kind="dynamic-execution" if is_module else "pure-function",
        subject_name=subject.__class__.__name__ if is_module else getattr(subject, "__name__", "pytorch_fn"),
        torch_version=str(torch.__version__),
        max_capture_depth=policy.max_capture_depth,
        exact_for_input=True,
        includes_functional_ops=True,
        includes_dynamic_control_flow=True,
        notes=tuple(notes),
    )
    graph = _finalize_composite_blocks(
        session.blocks_by_id,
        session.children_map,
        session.edges,
        session.input_ids,
        session.output_ids,
        provenance,
        warnings,
        session.root_id,
    )
    return graph, output


def capture_math_graph(
    subject: Any,
    inputs: Any,
    *,
    input_kwargs: Mapping[str, Any] | None = None,
    depth: DepthPolicy | int | str | None = None,
    backend: str = "auto",
    loss_fn: Any | None = None,
    targets: Any | None = None,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
) -> MathGraph:
    """Capture a hierarchical mathematical execution graph for any PyTorch model or function.

    Args:
        subject: A ``torch.nn.Module`` or any callable PyTorch function.
        inputs: Positional input tensor(s). Tuples unpack into positional args.
        input_kwargs: Optional keyword arguments passed to *subject*.
        depth: Global or per-block :class:`DepthPolicy`, integer depth, ``"all"``,
            or ``"leaf"``.
        backend: ``"auto"``, ``"fx"``, or ``"dispatch"``.
        loss_fn: Optional PyTorch loss module/function appended to the graph.
        targets: Optional target tensor(s) paired with ``loss_fn``.
        optimizer: Optional PyTorch optimizer appended as an optimization node.
        scheduler: Optional PyTorch LR scheduler linked to ``optimizer``.
    """
    if backend not in {"auto", "fx", "dispatch"}:
        raise ValueError("backend must be 'auto', 'fx', or 'dispatch'.")
    torch = _require_torch()
    policy = normalize_depth_policy(depth)
    is_module = isinstance(subject, torch.nn.Module)
    if not is_module and not callable(subject):
        raise TypeError("subject must be a torch.nn.Module or a callable PyTorch function.")

    args, kwargs = _prepare_call(subject, inputs, input_kwargs)

    if not is_module:
        if backend == "fx":
            raise ValueError("backend='fx' requires a torch.nn.Module; use backend='auto' or 'dispatch' for functions.")
        graph, out = _capture_dispatch(subject, args, kwargs, policy, is_module=False)
    elif backend == "dispatch":
        graph, out = _capture_dispatch(subject, args, kwargs, policy, is_module=True)
    else:
        is_leaf_torch_prim = subject.__class__.__module__.startswith("torch.nn") and (
            not list(subject.children()) or _is_compound_primitive(subject)
        )
        if is_leaf_torch_prim and backend == "auto":
            graph, out = _capture_dispatch(subject, args, kwargs, policy, is_module=True)
        else:
            try:
                graph, out = _capture_hierarchical_fx(subject, args, kwargs, policy)
            except Exception as exc:
                if backend == "fx":
                    raise RuntimeError(
                        f"torch.fx could not capture {subject.__class__.__name__}: {exc}"
                    ) from exc
                graph, out = _capture_dispatch(subject, args, kwargs, policy, is_module=True, fx_error=exc)

    return _attach_training_blocks(
        graph,
        subject_outputs=out,
        loss_fn=loss_fn,
        targets=targets,
        optimizer=optimizer,
        scheduler=scheduler,
    )


__all__ = ["capture_math_graph", "math_scope"]
