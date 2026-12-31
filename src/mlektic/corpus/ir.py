"""Framework-neutral hierarchical intermediate representation for mathematical corpora."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

VALID_MATH_STATUSES = frozenset({"exact", "specialized", "composed", "generic", "unavailable"})
VALID_BLOCK_KINDS = frozenset(
    {
        "root",
        "module",
        "function",
        "tensor_op",
        "scope",
        "loss",
        "optimizer",
        "scheduler",
        "input",
        "output",
    }
)


def _json_safe(value: Any) -> Any:
    """Convert dataclasses, tuples, and non-finite floats into strict JSON-safe objects."""
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class TensorMeta:
    """Compact metadata describing a tensor flowing between blocks."""

    shape: Tuple[Any, ...] | None = None
    dtype: str | None = None
    device: str | None = None
    requires_grad: bool | None = None


@dataclass(frozen=True)
class ParameterMeta:
    """Metadata for a learnable parameter or persistent buffer owned by a block."""

    name: str
    shape: Tuple[int, ...]
    dtype: str
    trainable: bool
    kind: str = "parameter"
    numel: int = 0


@dataclass(frozen=True)
class MathSpec:
    """Multi-granularity mathematical definition attached to a block."""

    domain_map: str
    symbolic: str
    instantiated: str
    backward: str
    glossary: Dict[str, str] = field(default_factory=dict)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    math_status: str = "generic"
    notes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate mathematical honesty status."""
        if self.math_status not in VALID_MATH_STATUSES:
            raise ValueError(
                f"math_status must be one of {sorted(VALID_MATH_STATUSES)}, got {self.math_status!r}."
            )


@dataclass(frozen=True)
class MathBlock:
    """One hierarchical computation node (module, function, op, scope, or training component)."""

    id: str
    name: str
    qualified_name: str
    kind: str
    role: str
    label: str
    parent_id: str | None
    children_ids: Tuple[str, ...]
    depth: int
    call_index: int = 1
    op: str = "module"
    target: str = ""
    module_type: str | None = None
    inputs: Tuple[TensorMeta, ...] = ()
    outputs: Tuple[TensorMeta, ...] = ()
    parameters: Tuple[ParameterMeta, ...] = ()
    math: MathSpec | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate block kind and depth invariants."""
        if self.kind not in VALID_BLOCK_KINDS:
            raise ValueError(f"kind must be one of {sorted(VALID_BLOCK_KINDS)}, got {self.kind!r}.")
        if self.depth < 0:
            raise ValueError(f"depth must be non-negative, got {self.depth}.")

    @property
    def is_composite(self) -> bool:
        """Return whether this block expands into child blocks."""
        return len(self.children_ids) > 0


@dataclass(frozen=True)
class MathEdge:
    """Directed tensor-flow or optimization edge between two blocks."""

    id: str
    source: str
    target: str
    source_port: int = 0
    target_port: int = 0
    kind: str = "data"
    tensor: TensorMeta | None = None
    label: str | None = None


@dataclass(frozen=True)
class CaptureProvenance:
    """Declare how faithfully the hierarchical graph represents the PyTorch program."""

    backend: str
    kind: str
    subject_name: str
    torch_version: str
    max_capture_depth: int | None
    exact_for_input: bool
    includes_functional_ops: bool
    includes_dynamic_control_flow: bool
    notes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MathGraph:
    """Hierarchical DAG representing a PyTorch model, function, or training step."""

    root_id: str
    blocks: Tuple[MathBlock, ...]
    edges: Tuple[MathEdge, ...]
    input_ids: Tuple[str, ...]
    output_ids: Tuple[str, ...]
    provenance: CaptureProvenance
    warnings: Tuple[str, ...] = ()
    schema_version: int = 1

    def block_map(self) -> Dict[str, MathBlock]:
        """Return blocks keyed by stable block identifier."""
        return {block.id: block for block in self.blocks}

    def children_of(self, block_id: str) -> Tuple[MathBlock, ...]:
        """Return direct child blocks in execution order."""
        mapping = self.block_map()
        block = mapping.get(block_id)
        if block is None:
            return ()
        return tuple(mapping[child_id] for child_id in block.children_ids if child_id in mapping)

    def ancestors_of(self, block_id: str) -> Tuple[str, ...]:
        """Return ancestor block IDs ordered from immediate parent up to root."""
        mapping = self.block_map()
        ancestors: List[str] = []
        seen: Set[str] = {block_id}
        current = mapping.get(block_id)
        while current is not None and current.parent_id is not None:
            parent_id = current.parent_id
            if parent_id in seen:
                break
            seen.add(parent_id)
            ancestors.append(parent_id)
            current = mapping.get(parent_id)
        return tuple(ancestors)

    def descendants_of(self, block_id: str) -> Tuple[str, ...]:
        """Return all descendant block IDs in pre-order traversal."""
        mapping = self.block_map()
        result: List[str] = []
        stack: List[str] = list(reversed(mapping[block_id].children_ids)) if block_id in mapping else []
        seen: Set[str] = set()
        while stack:
            current_id = stack.pop()
            if current_id in seen or current_id not in mapping:
                continue
            seen.add(current_id)
            result.append(current_id)
            children = mapping[current_id].children_ids
            for child_id in reversed(children):
                stack.append(child_id)
        return tuple(result)

    def max_depth(self) -> int:
        """Return the maximum nesting depth across all blocks in the graph."""
        return max((block.depth for block in self.blocks), default=0)

    def visible_subgraph(
        self,
        expanded_ids: Iterable[str],
    ) -> Tuple[Tuple[MathBlock, ...], Tuple[MathEdge, ...]]:
        """Project the hierarchical graph to the currently expanded blocks.

        A block is visible when ``parent_id is None`` or when its parent is both
        visible and present in ``expanded_ids``. Edges connecting hidden blocks
        are routed to their deepest visible ancestors; self-loops are removed
        and duplicate ``(source, target, kind)`` edges are deduplicated.
        """
        expanded_set = set(expanded_ids)
        mapping = self.block_map()
        visible_ids: Set[str] = set()

        def is_visible(block_id: str) -> bool:
            if block_id in visible_ids:
                return True
            block = mapping.get(block_id)
            if block is None:
                return False
            if block.parent_id is None:
                visible_ids.add(block_id)
                return True
            if block.parent_id in expanded_set and is_visible(block.parent_id):
                visible_ids.add(block_id)
                return True
            return False

        for block in self.blocks:
            is_visible(block.id)

        # If a composite block is expanded, hide its container box as an endpoint
        # only when routing edges, or keep container visible as a group while
        # routing data edges to its visible children.
        visible_blocks = tuple(block for block in self.blocks if block.id in visible_ids)

        def visible_endpoint(block_id: str) -> Optional[str]:
            current_id: Optional[str] = block_id
            seen: Set[str] = set()
            while current_id is not None and current_id not in seen:
                seen.add(current_id)
                if current_id in visible_ids:
                    return current_id
                block = mapping.get(current_id)
                current_id = block.parent_id if block is not None else None
            return None

        projected_edges: List[MathEdge] = []
        seen_edges: Set[Tuple[str, str, str]] = set()
        for edge in self.edges:
            mapped_source = visible_endpoint(edge.source)
            mapped_target = visible_endpoint(edge.target)
            if mapped_source is None or mapped_target is None:
                continue
            if mapped_source == mapped_target:
                continue
            dedup_key = (mapped_source, mapped_target, edge.kind)
            if dedup_key in seen_edges:
                continue
            seen_edges.add(dedup_key)
            projected_edges.append(
                MathEdge(
                    id=f"{mapped_source}->{mapped_target}:{edge.kind}:{len(projected_edges)}",
                    source=mapped_source,
                    target=mapped_target,
                    source_port=edge.source_port,
                    target_port=edge.target_port,
                    kind=edge.kind,
                    tensor=edge.tensor,
                    label=edge.label,
                )
            )

        return visible_blocks, tuple(projected_edges)

    def to_dict(self) -> Dict[str, Any]:
        """Return a strict JSON-compatible dictionary."""
        return _json_safe(asdict(self))


@dataclass(frozen=True)
class TensorStats:
    """Exact summary statistics for a tensor observed in a snapshot."""

    shape: Tuple[int, ...]
    dtype: str
    numel: int
    min: float | None
    max: float | None
    mean: float | None
    std: float | None
    l2_norm: float | None
    zero_fraction: float
    has_nan: bool
    has_inf: bool


@dataclass(frozen=True)
class TensorSnapshot:
    """Bounded numeric snapshot for one input, output, parameter, or gradient tensor."""

    name: str
    stats: TensorStats
    histogram_counts: Tuple[int, ...] = ()
    histogram_edges: Tuple[float, ...] = ()
    preview: Any = None
    preview_shape: Tuple[int, ...] | None = None
    is_exact_preview: bool = False


@dataclass(frozen=True)
class BlockSnapshot:
    """Captured numerical state of one block at a specific snapshot point."""

    block_id: str
    inputs: Tuple[TensorSnapshot, ...] = ()
    outputs: Tuple[TensorSnapshot, ...] = ()
    parameters: Dict[str, TensorSnapshot] = field(default_factory=dict)
    gradients: Dict[str, TensorSnapshot] = field(default_factory=dict)
    numeric_substitution_tex: str | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MathSnapshot:
    """A labeled point-in-time photograph of model math and tensor state."""

    id: str
    tag: str
    stage: str
    step: int | None = None
    epoch: int | None = None
    loss: float | None = None
    loss_formula: str | None = None
    metrics: Dict[str, float] = field(default_factory=dict)
    optimizer_lr: List[float] = field(default_factory=list)
    optimizer_state_norms: Dict[str, Dict[str, float]] = field(default_factory=dict)
    blocks: Dict[str, BlockSnapshot] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SnapshotBook:
    """Ordered collection of snapshots with A-vs-B comparison diagnostics."""

    snapshots: Tuple[MathSnapshot, ...] = ()

    def ids(self) -> Tuple[str, ...]:
        """Return snapshot IDs in capture order."""
        return tuple(snap.id for snap in self.snapshots)

    def get(self, snapshot_id_or_tag: str) -> MathSnapshot:
        """Resolve a snapshot by its ID or tag."""
        for snap in self.snapshots:
            if snap.id == snapshot_id_or_tag or snap.tag == snapshot_id_or_tag:
                return snap
        raise KeyError(f"Snapshot {snapshot_id_or_tag!r} not found.")

    def diff(self, id_a: str, id_b: str) -> Dict[str, Any]:
        """Compare snapshot ``id_a`` (baseline) against ``id_b`` (target).

        Args:
            id_a: Baseline snapshot ID or tag resolved via :meth:`get`.
            id_b: Target snapshot ID or tag resolved via :meth:`get`.

        Returns:
            JSON-safe dictionary containing ``step_delta``, ``loss_delta``, and
            per-block deltas across parameter L2 norms, output means/L2 norms,
            and gradient L2 norms.
        """
        snap_a = self.get(id_a)
        snap_b = self.get(id_b)

        loss_delta: float | None = None
        if (
            snap_a.loss is not None
            and snap_b.loss is not None
            and math.isfinite(snap_a.loss)
            and math.isfinite(snap_b.loss)
        ):
            loss_delta = snap_b.loss - snap_a.loss

        step_delta: int | None = None
        if snap_a.step is not None and snap_b.step is not None:
            step_delta = snap_b.step - snap_a.step

        block_ids = sorted(set(snap_a.blocks) | set(snap_b.blocks))
        block_diffs: Dict[str, Dict[str, Any]] = {}
        for block_id in block_ids:
            blk_a = snap_a.blocks.get(block_id)
            blk_b = snap_b.blocks.get(block_id)
            param_names = sorted(
                set(blk_a.parameters if blk_a else ()) | set(blk_b.parameters if blk_b else ())
            )
            param_deltas: Dict[str, Dict[str, float | None]] = {}
            sum_sq_delta = 0.0
            sum_sq_a = 0.0
            has_param_norm = False
            for p_name in param_names:
                p_a = blk_a.parameters.get(p_name) if blk_a else None
                p_b = blk_b.parameters.get(p_name) if blk_b else None
                norm_a = p_a.stats.l2_norm if p_a else None
                norm_b = p_b.stats.l2_norm if p_b else None
                delta_norm: float | None = None
                rel_delta: float | None = None
                if norm_a is not None and norm_b is not None:
                    delta_norm = norm_b - norm_a
                    rel_delta = abs(delta_norm) / max(abs(norm_a), 1e-12)
                    sum_sq_delta += delta_norm * delta_norm
                    sum_sq_a += norm_a * norm_a
                    has_param_norm = True
                param_deltas[p_name] = {
                    "a_l2": norm_a,
                    "b_l2": norm_b,
                    "norm_delta": delta_norm,
                    "relative_norm_delta": rel_delta,
                }

            total_param_delta = math.sqrt(sum_sq_delta) if has_param_norm else None
            total_param_rel = (
                total_param_delta / max(math.sqrt(sum_sq_a), 1e-12)
                if total_param_delta is not None
                else None
            )

            out_a = blk_a.outputs[0].stats if blk_a and blk_a.outputs else None
            out_b = blk_b.outputs[0].stats if blk_b and blk_b.outputs else None
            out_mean_delta = (
                out_b.mean - out_a.mean
                if out_a is not None and out_b is not None and out_a.mean is not None and out_b.mean is not None
                else None
            )
            out_l2_delta = (
                out_b.l2_norm - out_a.l2_norm
                if out_a is not None
                and out_b is not None
                and out_a.l2_norm is not None
                and out_b.l2_norm is not None
                else None
            )

            grad_a_sq = sum(
                (g.stats.l2_norm or 0.0) ** 2 for g in (blk_a.gradients.values() if blk_a else ())
            )
            grad_b_sq = sum(
                (g.stats.l2_norm or 0.0) ** 2 for g in (blk_b.gradients.values() if blk_b else ())
            )
            grad_l2_delta = (
                math.sqrt(grad_b_sq) - math.sqrt(grad_a_sq)
                if (blk_a and blk_a.gradients) or (blk_b and blk_b.gradients)
                else None
            )

            block_diffs[block_id] = {
                "param_deltas": param_deltas,
                "total_param_norm_delta": total_param_delta,
                "total_param_relative_delta": total_param_rel,
                "output_mean_delta": out_mean_delta,
                "output_l2_delta": out_l2_delta,
                "grad_l2_delta": grad_l2_delta,
            }

        return _json_safe(
            {
                "from_id": snap_a.id,
                "to_id": snap_b.id,
                "from_tag": snap_a.tag,
                "to_tag": snap_b.tag,
                "step_delta": step_delta,
                "loss_delta": loss_delta,
                "blocks": block_diffs,
            }
        )


@dataclass(frozen=True)
class GlobalMathSummary:
    """High-level mathematical summary across the entire captured algorithm."""

    forward_tex: str
    objective_tex: str | None
    optimizer_tex: str | None
    scheduler_tex: str | None
    total_parameters: int
    trainable_parameters: int
    parameter_inventory: Tuple[Dict[str, Any], ...] = ()


@dataclass(frozen=True)
class MathCorpusDocument:
    """Complete serializable mathematical corpus report consumed by exporters and HTML viewer."""

    title: str
    graph: MathGraph
    initial_expanded_ids: Tuple[str, ...]
    depth_policy: Dict[str, Any]
    snapshots: SnapshotBook
    global_math: GlobalMathSummary
    theme: str = "davinci"
    schema_version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        """Return a strict JSON-serializable payload."""
        return _json_safe(asdict(self))

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize the document to strict JSON without NaN/Infinity tokens.

        Args:
            indent: Optional JSON indentation width for pretty-printed output.

        Returns:
            UTF-8 strict JSON representation safe for file export or HTML
            embedding.
        """
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, indent=indent)

    def find(self, query: str) -> Tuple[MathBlock, ...]:
        """Return blocks matching *query* by path, label, role, or module type."""
        needle = str(query).strip().lower()
        if not needle:
            return ()
        return tuple(
            blk
            for blk in self.graph.blocks
            if needle in blk.qualified_name.lower()
            or needle in blk.label.lower()
            or needle in blk.role.lower()
            or needle in (blk.module_type or "").lower()
            or needle == blk.id.lower()
        )

    def repeated_groups(self) -> Tuple[Any, ...]:
        """Detect contiguous homogeneous sibling runs for ``× N`` folding."""
        from .analysis import detect_repeated_groups

        return detect_repeated_groups(self.graph)

    def compute_budget(self) -> Dict[str, Any]:
        """Return analytical MACs, FLOPs, and activation byte estimates."""
        from .analysis import estimate_corpus_compute

        return estimate_corpus_compute(self.graph)

    def diagnose(self, snapshot_id: str | None = None) -> Tuple[Any, ...]:
        """Run numerical health diagnostics on *snapshot_id* (or the latest snapshot)."""
        from .analysis import diagnose_snapshot

        snap = (
            self.snapshots.get(snapshot_id)
            if snapshot_id is not None
            else (self.snapshots.snapshots[-1] if self.snapshots.snapshots else None)
        )
        return diagnose_snapshot(self.graph, snap)

    def summary(self, *, max_depth: int | None = None, include_compute: bool = True) -> str:
        """Return a compact plain-text tree summary of blocks, shapes, params, and compute."""
        lines = [
            f"{self.title} ({len(self.graph.blocks)} blocks, "
            f"{self.global_math.total_parameters:,} params, "
            f"{len(self.snapshots.snapshots)} snapshots)",
        ]
        budget = self.compute_budget() if include_compute else None
        if budget is not None:
            lines.append(
                f"Estimated compute: {budget['total_macs']:,} MACs, "
                f"{budget['total_flops']:,} FLOPs, "
                f"{budget['total_activation_bytes']:,} activation bytes"
            )
        groups = self.repeated_groups()
        if groups:
            lines.append(
                "Repeated runs: " + ", ".join(f"{g.label} x{g.count}" for g in groups)
            )
        findings = self.diagnose()
        if findings:
            preview = ", ".join(f"{f.qualified_name}:{f.kind}" for f in findings[:5])
            lines.append(f"Health alerts ({len(findings)}): {preview}")
        lines.append("-" * 60)
        for blk in self.graph.blocks:
            if max_depth is not None and blk.depth > max_depth:
                continue
            indent = "  " * blk.depth
            out_shape = (
                "x".join(str(d) for d in blk.outputs[0].shape)
                if blk.outputs
                else "?"
            )
            params = sum(p.numel for p in blk.parameters if p.kind == "parameter")
            p_str = f" | {params:,}p" if params else ""
            lines.append(f"{indent}{blk.qualified_name} [{blk.label}] -> ({out_shape}){p_str}")
        return "\n".join(lines)

    def explain(self, query: str, *, snapshot_id: str | None = None) -> str:
        """Return a focused mathematical explanation string for the first matching block."""
        matches = self.find(query)
        if not matches:
            raise KeyError(f"No block matching {query!r} found in corpus document.")
        blk = matches[0]
        snap = (
            self.snapshots.get(snapshot_id)
            if snapshot_id is not None
            else (self.snapshots.snapshots[-1] if self.snapshots.snapshots else None)
        )
        lines = [
            f"Block: {blk.qualified_name} ({blk.label})",
            f"  Role: {blk.role} | Depth: {blk.depth} | Kind: {blk.kind}",
        ]
        if blk.math is not None:
            lines.extend(
                [
                    f"  Domain:   {blk.math.domain_map}",
                    f"  Forward:  {blk.math.instantiated or blk.math.symbolic}",
                    f"  Backward: {blk.math.backward}",
                ]
            )
        est = self.compute_budget()["blocks"].get(blk.id, {})
        if est.get("flops") is not None or est.get("activation_bytes") is not None:
            lines.append(
                f"  Compute:  macs={est.get('macs')}, flops={est.get('flops')}, "
                f"act_bytes={est.get('activation_bytes')}"
            )
        if snap is not None and blk.id in snap.blocks:
            b_snap = snap.blocks[blk.id]
            if b_snap.numeric_substitution_tex:
                lines.append(f"  Numeric ({snap.tag}): {b_snap.numeric_substitution_tex}")
        findings = [f for f in self.diagnose(snapshot_id) if f.block_id == blk.id]
        for finding in findings:
            lines.append(f"  Alert [{finding.severity}]: {finding.message}")
        return "\n".join(lines)


__all__ = [
    "BlockSnapshot",
    "CaptureProvenance",
    "GlobalMathSummary",
    "MathBlock",
    "MathCorpusDocument",
    "MathEdge",
    "MathGraph",
    "MathSnapshot",
    "MathSpec",
    "ParameterMeta",
    "SnapshotBook",
    "TensorMeta",
    "TensorSnapshot",
    "TensorStats",
    "VALID_BLOCK_KINDS",
    "VALID_MATH_STATUSES",
]
