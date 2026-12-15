"""Automatic mathematical composition for composite blocks and global summaries."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Dict, List, Sequence

from .corpus import CORPUS_REGISTRY, build_domain_map
from .ir import GlobalMathSummary, MathBlock, MathGraph, MathSpec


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


def _short_symbol(block: MathBlock, index: int) -> str:
    """Return a clean LaTeX function token for a block in composed equations."""
    label = _escape_tex_text(block.label or block.name or f"B_{index}")
    if block.module_type == "ReLU" or block.label == "ReLU":
        return r"\operatorname{ReLU}"
    if block.module_type == "Sigmoid" or block.label == "Sigmoid":
        return r"\sigma"
    if block.module_type == "Tanh" or block.label == "Tanh":
        return r"\tanh"
    if block.module_type == "GELU" or block.label == "GELU":
        return r"\operatorname{GELU}"
    if block.module_type == "Softmax" or block.label == "Softmax":
        return r"\operatorname{softmax}"
    if block.module_type == "Linear":
        return rf"L_{{{index}}}"
    if block.module_type and block.module_type.startswith("Conv"):
        return rf"\operatorname{{Conv}}_{{{index}}}"
    if block.role == "merge" and block.label == "Add":
        return r"\operatorname{Add}"
    return rf"\mathcal{{F}}_{{\text{{{label}}}}}^{{({index})}}"


def _topological_children(children: Sequence[MathBlock], graph: MathGraph) -> List[MathBlock]:
    """Order direct children topologically using edges inside their parent."""
    child_ids = {c.id for c in children}
    if len(children) <= 1:
        return list(children)
    mapping = {c.id: c for c in children}
    adj: Dict[str, List[str]] = defaultdict(list)
    indegree: Dict[str, int] = {c.id: 0 for c in children}

    # Project graph edges onto direct children
    block_map = graph.block_map()

    def child_ancestor(block_id: str) -> str | None:
        curr: str | None = block_id
        seen = set()
        while curr is not None and curr not in seen:
            seen.add(curr)
            if curr in child_ids:
                return curr
            blk = block_map.get(curr)
            curr = blk.parent_id if blk is not None else None
        return None

    seen_pairs = set()
    for edge in graph.edges:
        src = child_ancestor(edge.source)
        tgt = child_ancestor(edge.target)
        if src and tgt and src != tgt and (src, tgt) not in seen_pairs:
            seen_pairs.add((src, tgt))
            adj[src].append(tgt)
            indegree[tgt] += 1

    queue = deque([c.id for c in children if indegree[c.id] == 0])
    ordered: List[MathBlock] = []
    while queue:
        cid = queue.popleft()
        ordered.append(mapping[cid])
        for nxt in adj[cid]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    for c in children:
        if c not in ordered:
            ordered.append(c)
    return ordered


def compose_block_math(block: MathBlock, graph: MathGraph) -> MathSpec:
    """Synthesize a multi-granularity ``MathSpec`` for a composite block from its children.

    Args:
        block: Target composite :class:`MathBlock` whose child sub-blocks are
            topologically ordered to assemble composed forward and backward
            equations.
        graph: Parent :class:`MathGraph` containing child blocks and edges.

    Returns:
        Composed :class:`MathSpec` with ``domain_map``, ``symbolic``,
        ``instantiated``, Jacobian chain ``backward``, and symbol ``glossary``.
    """
    children = _topological_children(graph.children_of(block.id), graph)
    if not children:
        if block.math is not None:
            return block.math
        return MathSpec(
            domain_map=build_domain_map(block.inputs, block.outputs),
            symbolic=rf"\mathbf{{y}} = \mathcal{{B}}_{{{block.call_index}}}(\mathbf{{x}})",
            instantiated=rf"\mathbf{{y}} = \text{{{_escape_tex_text(block.label)}}}(\mathbf{{x}})",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\left(\frac{\partial \mathbf{y}}{\partial \mathbf{x}}\right)^{\!\mathsf{T}}"
                r"\nabla_{\mathbf{y}}\mathcal{L}"
            ),
            math_status="generic",
        )

    # Project nested operations onto their direct child blocks.
    child_ids = {c.id for c in children}
    block_map = graph.block_map()

    def _direct_child(node_id: str) -> str | None:
        curr: str | None = node_id
        seen = set()
        while curr is not None and curr not in seen:
            seen.add(curr)
            if curr in child_ids:
                return curr
            b = block_map.get(curr)
            curr = b.parent_id if b is not None else None
        return None

    # Deduplicate only for sorting. Each argument occurrence contributes a VJP.
    incoming = defaultdict(list)
    external = {}
    if block.id == graph.root_id:
        external = {(bid, 0): rf"\mathbf{{x}}_{{{i}}}" for i, bid in enumerate(graph.input_ids, 1)}
    exits = []
    for edge in graph.edges:
        if edge.kind != "data":
            continue
        src, dst = _direct_child(edge.source), _direct_child(edge.target)
        if src and not dst:
            exits.append((edge.target_port, src, edge.source_port))
        if not dst or src == dst:
            continue
        if src is None:
            key = (edge.source, edge.source_port)
            src = external.setdefault(key, rf"\mathbf{{x}}_{{{len(external)+1}}}")
        incoming[dst].append((edge.target_port, src, edge.source_port))

    args = {}
    for child in children:
        operands = []
        for _, src, port in sorted(incoming[child.id], key=lambda item: item[0]):
            if len(external) == 1 and src in external.values():
                src = r"\mathbf{x}"
            operands.append((src, port))
        for slot, value in child.metadata.get("literal_ports", {}).items():
            operands.insert(int(slot), (str(value), 0))
        args[child.id] = operands

    is_chain = (
        len(external) <= 1 and len(exits) <= 1
        and (not exits or exits[0][1:] == (children[-1].id, 0))
        and children[0].op != "get_attr"
        and args[children[0].id] in ([], [(r"\mathbf{x}", 0)])
        and all(args[c.id] == [(children[i-1].id, 0)] for i, c in enumerate(children) if i)
    )
    if is_chain and len(children) <= 5:
        expr = r"\mathbf{x}"
        for idx, child in enumerate(children, start=1):
            sym = _short_symbol(child, idx)
            expr = rf"{sym}\!\left({expr}\right)"
        symbolic = rf"\mathbf{{y}} = {expr}"
    else:
        lines = []
        names = {c.id: rf"\mathbf{{h}}_{{{i}}}" for i, c in enumerate(children, 1)}

        def operand(src, port):
            name = names.get(src, src)
            if src in names and (port or len(block_map[src].outputs) > 1):
                return rf"({name})_{{{port}}}"
            return name

        for idx, child in enumerate(children, 1):
            preds = [operand(*pair) for pair in args[child.id]]
            if child.op == "get_attr":
                expr = rf"\text{{{_escape_tex_text(child.target)}}}"
            elif child.label in {"Add", "Subtract"} and len(preds) == 2:
                expr = (" + " if child.label == "Add" else " - ").join(preds)
            else:
                arg_str = ", ".join(preds) if preds else r"\mathbf{x}"
                expr = rf"{_short_symbol(child, idx)}\!\left({arg_str}\right)"
            lines.append(rf"{names[child.id]} &= {expr}")
        results = [operand(src, port) for _, src, port in sorted(exits, key=lambda x: x[0])]
        lines.append(r"\mathbf{y} &= " + (", ".join(results) or names[children[-1].id]))
        symbolic = r"\begin{aligned} " + r" \\ ".join(lines) + r" \end{aligned}"

    stage_defs = []
    for idx, child in enumerate(children, start=1):
        child_sym = child.math.symbolic if child.math else _short_symbol(child, idx)
        stage_defs.append(rf"\text{{{idx}. {_escape_tex_text(child.label)}: }}\; {child_sym}")
    instantiated = (
        r"\begin{aligned} "
        + r" \\ ".join(stage_defs[:8])
        + (r" \\ \vdots" if len(stage_defs) > 8 else "")
        + r" \end{aligned}"
    )

    if is_chain:
        factors = " ".join(rf"J_{{{i}}}^{{\mathsf{{T}}}}" for i in range(1, len(children)+1))
        backward = rf"\nabla_x\mathcal{{L}} = {factors} \nabla_y\mathcal{{L}}"
    else:
        backward = (
            r"\bar h_i=\sum_{(j,p):\,a_{j,p}=h_i}"
            r"\left(\frac{\partial h_j}{\partial a_{j,p}}\right)^{\mathsf{T}}\bar h_j,"
            r"\quad \bar y=\nabla_y\mathcal{L}"
        )
    glossary = {
        r"\mathbf{x}": f"Input to {block.label}",
        r"\mathbf{y}": f"Output of {block.label}",
        r"a_{j,p}": "Argument at port p of operation j (one term per occurrence)",
        r"J_k": "Jacobian of sub-block k",
    }
    return MathSpec(
        domain_map=build_domain_map(block.inputs, block.outputs),
        symbolic=symbolic,
        instantiated=instantiated,
        backward=backward,
        glossary=glossary,
        hyperparameters=block.math.hyperparameters if block.math else {},
        math_status="composed",
        notes=(f"Automatically composed from {len(children)} direct sub-blocks.",),
    )


def build_global_math(
    graph: MathGraph,
    *,
    loss_fn: Any | None = None,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
) -> GlobalMathSummary:
    """Build top-level mathematical summary and parameter inventory from *graph*.

    Args:
        graph: Captured :class:`MathGraph` of the model or PyTorch callable.
        loss_fn: Optional PyTorch loss module/callable used if no explicit loss
            block exists inside *graph*.
        optimizer: Optional PyTorch optimizer instance used to document parameter
            update rules.
        scheduler: Optional PyTorch LR scheduler instance used to document
            learning-rate schedule equations.

    Returns:
        Immutable :class:`GlobalMathSummary` aggregating end-to-end formulas,
        parameter counts, and deduplicated tensor inventory.
    """
    mapping = graph.block_map()
    root = mapping.get(graph.root_id)
    if root is not None and root.math is not None:
        forward_tex = root.math.symbolic
    elif root is not None:
        forward_tex = compose_block_math(root, graph).symbolic
    else:
        forward_tex = r"\hat{\mathbf{y}} = f_\Theta(\mathbf{x})"

    objective_tex: str | None = None
    optimizer_tex: str | None = None
    scheduler_tex: str | None = None

    for block in graph.blocks:
        if block.kind == "loss" and block.math is not None and objective_tex is None:
            objective_tex = block.math.instantiated or block.math.symbolic
        elif block.kind == "optimizer" and block.math is not None and optimizer_tex is None:
            optimizer_tex = block.math.instantiated or block.math.symbolic
        elif block.kind == "scheduler" and block.math is not None and scheduler_tex is None:
            scheduler_tex = block.math.instantiated or block.math.symbolic

    if objective_tex is None and loss_fn is not None:
        _role, _label, spec = CORPUS_REGISTRY.describe_loss(loss_fn)
        objective_tex = spec.instantiated or spec.symbolic
    if optimizer_tex is None and optimizer is not None:
        _role, _label, spec = CORPUS_REGISTRY.describe_optimizer(optimizer)
        optimizer_tex = spec.instantiated or spec.symbolic
    if scheduler_tex is None and scheduler is not None:
        _role, _label, spec = CORPUS_REGISTRY.describe_scheduler(scheduler)
        scheduler_tex = spec.instantiated or spec.symbolic

    total_params = 0
    trainable_params = 0
    inventory: List[Dict[str, Any]] = []
    aliases = root.metadata.get("parameter_aliases") if root else None
    seen_param_keys = set()
    # Prefer a concrete call site, then include unused parameters from the root.
    for block in sorted(graph.blocks, key=lambda b: b.id == graph.root_id):
        for param in block.parameters:
            if param.kind != "parameter":
                continue
            path = "" if block is root or block.target == "<root>" else (block.target or block.qualified_name)
            name = f"{path}.{param.name}" if path else param.name
            key = aliases.get(name, name) if aliases is not None else name
            if key in seen_param_keys:
                continue
            seen_param_keys.add(key)
            numel = param.numel
            if numel == 0 and param.shape:
                prod = 1
                for dim in param.shape:
                    prod *= int(dim)
                numel = prod
            total_params += numel
            if param.trainable:
                trainable_params += numel
            inventory.append(
                {
                    "canonical_name": key,
                    "block_id": block.id,
                    "block_path": block.qualified_name,
                    "name": param.name,
                    "shape": list(param.shape),
                    "dtype": param.dtype,
                    "trainable": param.trainable,
                    "numel": numel,
                }
            )

    return GlobalMathSummary(
        forward_tex=forward_tex,
        objective_tex=objective_tex,
        optimizer_tex=optimizer_tex,
        scheduler_tex=scheduler_tex,
        total_parameters=total_params,
        trainable_parameters=trainable_params,
        parameter_inventory=tuple(inventory),
    )


__all__ = ["build_global_math", "compose_block_math"]
