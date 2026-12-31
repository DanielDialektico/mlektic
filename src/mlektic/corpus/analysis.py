"""Torch-free structural analysis, architecture diffs, compute budgets, and health diagnostics."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Tuple

from .ir import MathBlock, MathCorpusDocument, MathGraph, MathSnapshot, TensorMeta

_DTYPE_BYTES: Dict[str, int] = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "bfloat16": 2,
    "half": 2,
    "int32": 4,
    "uint32": 4,
    "float32": 4,
    "float": 4,
    "int64": 8,
    "uint64": 8,
    "float64": 8,
    "double": 8,
    "complex64": 8,
    "complex128": 16,
}


def _prod(shape: Tuple[int | str, ...]) -> int | None:
    total = 1
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            return None
        total *= dim
    return total


def _dtype_size(dtype: str) -> int:
    cleaned = str(dtype).lower().replace("torch.", "")
    return _DTYPE_BYTES.get(cleaned, 4)


def _tensor_bytes(tensors: Tuple[TensorMeta, ...]) -> int | None:
    total = 0
    found = False
    for meta in tensors:
        numel = _prod(meta.shape)
        if numel is None:
            continue
        found = True
        total += numel * _dtype_size(meta.dtype)
    return total if found else None


def _shape_sig(tensors: Tuple[TensorMeta, ...]) -> Tuple[Tuple[str, ...], ...]:
    return tuple(tuple(str(d) for d in t.shape) for t in tensors)


@dataclass(frozen=True)
class CorpusDiff:
    """Structural and mathematical comparison between two :class:`MathCorpusDocument` objects."""

    before_title: str
    after_title: str
    before_parameters: int
    after_parameters: int
    parameter_delta: int
    added_blocks: Tuple[Dict[str, Any], ...]
    removed_blocks: Tuple[Dict[str, Any], ...]
    modified_blocks: Tuple[Dict[str, Any], ...]
    unchanged_count: int
    global_changes: Dict[str, Tuple[str | None, str | None]]

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation of the architecture diff."""
        return asdict(self)

    def summary(self) -> str:
        """Return a concise plain-text summary of structural and mathematical changes."""
        sign = "+" if self.parameter_delta >= 0 else ""
        lines = [
            f"Corpus Diff: {self.before_title} -> {self.after_title}",
            f"  Parameters: {self.before_parameters:,} -> {self.after_parameters:,} ({sign}{self.parameter_delta:,})",
            f"  Blocks: +{len(self.added_blocks)} added, -{len(self.removed_blocks)} removed, "
            f"~{len(self.modified_blocks)} modified, {self.unchanged_count} unchanged",
        ]
        if self.added_blocks:
            lines.append("  Added: " + ", ".join(b["qualified_name"] for b in self.added_blocks[:8]))
        if self.removed_blocks:
            lines.append("  Removed: " + ", ".join(b["qualified_name"] for b in self.removed_blocks[:8]))
        if self.modified_blocks:
            for item in self.modified_blocks[:8]:
                fields = ", ".join(item["changes"].keys())
                lines.append(f"  Modified: {item['qualified_name']} ({fields})")
        if self.global_changes:
            lines.append("  Global equations changed: " + ", ".join(sorted(self.global_changes)))
        return "\n".join(lines)

    def to_markdown(self) -> str:
        """Render the architecture diff as Markdown."""
        sign = "+" if self.parameter_delta >= 0 else ""
        lines = [
            f"# Architecture Diff: {self.before_title} → {self.after_title}",
            "",
            f"- **Parameters:** {self.before_parameters:,} → {self.after_parameters:,} "
            f"({sign}{self.parameter_delta:,})",
            f"- **Added:** {len(self.added_blocks)} | **Removed:** {len(self.removed_blocks)} | "
            f"**Modified:** {len(self.modified_blocks)} | **Unchanged:** {self.unchanged_count}",
        ]
        if self.added_blocks:
            lines.extend(["", "## Added Blocks"])
            for blk in self.added_blocks:
                lines.append(f"- `{blk['qualified_name']}` ({blk['label']}, {blk['parameters']:,} params)")
        if self.removed_blocks:
            lines.extend(["", "## Removed Blocks"])
            for blk in self.removed_blocks:
                lines.append(f"- `{blk['qualified_name']}` ({blk['label']}, {blk['parameters']:,} params)")
        if self.modified_blocks:
            lines.extend(["", "## Modified Blocks"])
            for blk in self.modified_blocks:
                changed = ", ".join(f"`{k}`" for k in blk["changes"])
                lines.append(f"- `{blk['qualified_name']}` — changed: {changed}")
        if self.global_changes:
            lines.extend(["", "## Global Equation Changes"])
            for key, (old_tex, new_tex) in self.global_changes.items():
                lines.append(f"- **{key}**:")
                lines.append(f"  - Before: `{old_tex or '—'}`")
                lines.append(f"  - After: `{new_tex or '—'}`")
        return "\n".join(lines) + "\n"


def _block_param_count(block: MathBlock) -> int:
    return sum(p.numel for p in block.parameters if p.kind == "parameter")


def diff_corpus(doc_before: MathCorpusDocument, doc_after: MathCorpusDocument) -> CorpusDiff:
    """Compare two :class:`MathCorpusDocument` objects structurally and mathematically.

    Blocks are aligned by ``qualified_name``. The diff reports added, removed,
    and modified blocks (label, role, tensor shapes, parameter counts, and
    forward/backward equations) alongside global objective/optimizer changes.
    """
    before_map = {b.qualified_name: b for b in doc_before.graph.blocks}
    after_map = {b.qualified_name: b for b in doc_after.graph.blocks}

    added: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    modified: List[Dict[str, Any]] = []
    unchanged = 0

    for name in sorted(set(after_map) - set(before_map)):
        blk = after_map[name]
        added.append(
            {
                "id": blk.id,
                "qualified_name": name,
                "label": blk.label,
                "role": blk.role,
                "parameters": _block_param_count(blk),
                "outputs": _shape_sig(blk.outputs),
            }
        )

    for name in sorted(set(before_map) - set(after_map)):
        blk = before_map[name]
        removed.append(
            {
                "id": blk.id,
                "qualified_name": name,
                "label": blk.label,
                "role": blk.role,
                "parameters": _block_param_count(blk),
                "outputs": _shape_sig(blk.outputs),
            }
        )

    for name in sorted(set(before_map) & set(after_map)):
        a, b = before_map[name], after_map[name]
        changes: Dict[str, Tuple[Any, Any]] = {}
        if a.label != b.label:
            changes["label"] = (a.label, b.label)
        if a.role != b.role:
            changes["role"] = (a.role, b.role)
        in_a, in_b = _shape_sig(a.inputs), _shape_sig(b.inputs)
        if in_a != in_b:
            changes["inputs"] = (in_a, in_b)
        out_a, out_b = _shape_sig(a.outputs), _shape_sig(b.outputs)
        if out_a != out_b:
            changes["outputs"] = (out_a, out_b)
        p_a, p_b = _block_param_count(a), _block_param_count(b)
        if p_a != p_b:
            changes["parameters"] = (p_a, p_b)
        fwd_a = a.math.instantiated or a.math.symbolic if a.math else None
        fwd_b = b.math.instantiated or b.math.symbolic if b.math else None
        if fwd_a != fwd_b:
            changes["forward_tex"] = (fwd_a, fwd_b)
        bwd_a = a.math.backward if a.math else None
        bwd_b = b.math.backward if b.math else None
        if bwd_a != bwd_b:
            changes["backward_tex"] = (bwd_a, bwd_b)

        if changes:
            modified.append({"qualified_name": name, "changes": changes})
        else:
            unchanged += 1

    global_changes: Dict[str, Tuple[str | None, str | None]] = {}
    for field_name in ("forward_tex", "objective_tex", "optimizer_tex", "scheduler_tex"):
        old_val = getattr(doc_before.global_math, field_name)
        new_val = getattr(doc_after.global_math, field_name)
        if old_val != new_val:
            global_changes[field_name] = (old_val, new_val)

    p_before = doc_before.global_math.total_parameters
    p_after = doc_after.global_math.total_parameters
    return CorpusDiff(
        before_title=doc_before.title,
        after_title=doc_after.title,
        before_parameters=p_before,
        after_parameters=p_after,
        parameter_delta=p_after - p_before,
        added_blocks=tuple(added),
        removed_blocks=tuple(removed),
        modified_blocks=tuple(modified),
        unchanged_count=unchanged,
        global_changes=global_changes,
    )


@dataclass(frozen=True)
class RepeatedBlockGroup:
    """Contiguous sequence of structurally identical sibling blocks (for ``× N`` folding)."""

    parent_id: str | None
    label: str
    signature: str
    member_ids: Tuple[str, ...]
    member_names: Tuple[str, ...]

    @property
    def count(self) -> int:
        """Number of repeated block instances in this group."""
        return len(self.member_ids)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary of this repeated block group."""
        return {
            "parent_id": self.parent_id,
            "label": self.label,
            "signature": self.signature,
            "member_ids": list(self.member_ids),
            "member_names": list(self.member_names),
            "count": self.count,
        }


def _structural_signature(block: MathBlock, block_map: Mapping[str, MathBlock]) -> Tuple[Any, ...]:
    child_labels = tuple(
        block_map[cid].label for cid in block.children_ids if cid in block_map
    )
    param_shapes = tuple(
        (p.name, tuple(str(d) for d in p.shape), p.kind) for p in block.parameters
    )
    return (block.kind, block.role, block.label, block.module_type, child_labels, param_shapes)


def detect_repeated_groups(graph: MathGraph) -> Tuple[RepeatedBlockGroup, ...]:
    """Detect contiguous homogeneous sibling runs suitable for ``× N`` graph folding."""
    block_map = graph.block_map()
    groups: List[RepeatedBlockGroup] = []
    parents: List[str | None] = [b.id for b in graph.blocks if b.children_ids]

    for parent_id in parents:
        children = list(graph.children_of(parent_id)) if parent_id is not None else []
        if len(children) < 2:
            continue
        run: List[MathBlock] = [children[0]]
        run_sig = _structural_signature(children[0], block_map)
        for child in children[1:]:
            sig = _structural_signature(child, block_map)
            if sig == run_sig:
                run.append(child)
                continue
            if len(run) >= 2 and run[0].kind == "module":
                groups.append(
                    RepeatedBlockGroup(
                        parent_id=parent_id,
                        label=run[0].label,
                        signature="|".join(str(part) for part in run_sig[:4]),
                        member_ids=tuple(b.id for b in run),
                        member_names=tuple(b.qualified_name for b in run),
                    )
                )
            run = [child]
            run_sig = sig
        if len(run) >= 2 and run[0].kind == "module":
            groups.append(
                RepeatedBlockGroup(
                    parent_id=parent_id,
                    label=run[0].label,
                    signature="|".join(str(part) for part in run_sig[:4]),
                    member_ids=tuple(b.id for b in run),
                    member_names=tuple(b.qualified_name for b in run),
                )
            )
    return tuple(groups)


def estimate_block_compute(block: MathBlock) -> Dict[str, int | None]:
    """Analytically estimate ``macs``, ``flops``, and ``activation_bytes`` for *block*."""
    act_bytes = _tensor_bytes(block.outputs)
    if block.children_ids:
        return {"macs": None, "flops": None, "activation_bytes": act_bytes}

    in0 = block.inputs[0] if block.inputs else None
    out0 = block.outputs[0] if block.outputs else None
    mtype = block.module_type or block.label
    macs: int | None = None
    flops: int | None = None

    if mtype == "Linear" and in0 and out0:
        out_numel = _prod(out0.shape)
        in_last = in0.shape[-1] if in0.shape else None
        if out_numel is not None and isinstance(in_last, int):
            macs = out_numel * in_last
            flops = 2 * macs
            if any(p.name == "bias" for p in block.parameters):
                flops += out_numel
    elif mtype in {"Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"}:
        if out0:
            out_numel = _prod(out0.shape)
            weight = next((p for p in block.parameters if p.name == "weight"), None)
            if out_numel is not None and weight is not None and len(weight.shape) >= 2:
                k_per_out = _prod(weight.shape[1:])
                if k_per_out is not None:
                    macs = out_numel * k_per_out
                    flops = 2 * macs
    elif mtype == "Bilinear" and in0 and out0:
        out_numel = _prod(out0.shape)
        weight = next((p for p in block.parameters if p.name == "weight"), None)
        if out_numel is not None and weight is not None and len(weight.shape) == 3:
            per_out = weight.shape[1] * weight.shape[2]
            macs = out_numel * per_out
            flops = 2 * macs
    elif mtype in {"MatMul", "BatchMatMul", "matmul", "mm", "bmm"} and len(block.inputs) >= 2 and out0:
        out_numel = _prod(out0.shape)
        k_dim = block.inputs[0].shape[-1] if block.inputs[0].shape else None
        if out_numel is not None and isinstance(k_dim, int):
            macs = out_numel * k_dim
            flops = 2 * macs
    elif mtype in {"MultiheadAttention", "scaled_dot_product_attention"} and in0 and out0:
        if len(in0.shape) >= 3 and all(isinstance(d, int) for d in in0.shape[:3]):
            batch, seq_len, d_model = int(in0.shape[0]), int(in0.shape[1]), int(in0.shape[2])
            attn_macs = 2 * batch * seq_len * seq_len * d_model
            proj_macs = 4 * batch * seq_len * d_model * d_model if mtype == "MultiheadAttention" else 0
            macs = attn_macs + proj_macs
            flops = 2 * macs
    elif mtype in {"LayerNorm", "RMSNorm", "GroupNorm", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d"} and out0:
        out_numel = _prod(out0.shape)
        if out_numel is not None:
            flops = 5 * out_numel
    elif mtype == "Embedding" and out0:
        macs = 0
        flops = 0
    elif block.role == "activation" and out0:
        out_numel = _prod(out0.shape)
        if out_numel is not None:
            flops = out_numel
    elif block.label in {"Add", "Subtract", "Multiply", "Divide"} and out0:
        out_numel = _prod(out0.shape)
        if out_numel is not None:
            flops = out_numel

    return {"macs": macs, "flops": flops, "activation_bytes": act_bytes}


def estimate_corpus_compute(graph: MathGraph) -> Dict[str, Any]:
    """Aggregate analytical MACs, FLOPs, and activation bytes across all leaf blocks."""
    per_block: Dict[str, Dict[str, int | None]] = {}
    total_macs = 0
    total_flops = 0
    total_bytes = 0
    for blk in graph.blocks:
        est = estimate_block_compute(blk)
        per_block[blk.id] = est
        if not blk.children_ids:
            if est["macs"] is not None:
                total_macs += est["macs"]
            if est["flops"] is not None:
                total_flops += est["flops"]
            if est["activation_bytes"] is not None:
                total_bytes += est["activation_bytes"]
    return {
        "total_macs": total_macs,
        "total_flops": total_flops,
        "total_activation_bytes": total_bytes,
        "blocks": per_block,
    }


@dataclass(frozen=True)
class HealthFinding:
    """Numerical health alert detected on a captured block snapshot."""

    block_id: str
    qualified_name: str
    kind: str
    severity: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        """Return a JSON-serializable finding dictionary."""
        return asdict(self)


def diagnose_snapshot(graph: MathGraph, snapshot: MathSnapshot | None) -> Tuple[HealthFinding, ...]:
    """Detect numerical health issues (NaN/Inf, dead/saturated activations, bad gradients)."""
    if snapshot is None:
        return ()
    findings: List[HealthFinding] = []
    grad_norms: List[Tuple[MathBlock, float]] = []

    for blk in graph.blocks:
        b_snap = snapshot.blocks.get(blk.id)
        if b_snap is None:
            continue

        # 1. NaN / Inf across outputs, parameters, or gradients
        for label, tensors in (
            ("output", b_snap.outputs),
            ("parameter", tuple(b_snap.parameters.values())),
            ("gradient", tuple(b_snap.gradients.values())),
        ):
            for t in tensors:
                if t.stats.has_nan or t.stats.has_inf:
                    tag = "NaN" if t.stats.has_nan else "Inf"
                    findings.append(
                        HealthFinding(
                            block_id=blk.id,
                            qualified_name=blk.qualified_name,
                            kind="nan_or_inf",
                            severity="error",
                            message=f"{tag} detected in {label} tensor '{t.name}'.",
                        )
                    )

        # 2. Dead or saturated activations
        if blk.role == "activation" and b_snap.outputs:
            out0 = b_snap.outputs[0].stats
            if out0.numel >= 4 and out0.zero_fraction >= 0.95:
                findings.append(
                    HealthFinding(
                        block_id=blk.id,
                        qualified_name=blk.qualified_name,
                        kind="dead_activations",
                        severity="warning",
                        message=f"{out0.zero_fraction * 100:.1f}% zero activations (possible dead units).",
                    )
                )
            elif (
                blk.label in {"Sigmoid", "Tanh"}
                and out0.numel >= 4
                and out0.std is not None
                and out0.mean is not None
                and out0.std < 1e-3
                and abs(out0.mean) > 0.9
            ):
                findings.append(
                    HealthFinding(
                        block_id=blk.id,
                        qualified_name=blk.qualified_name,
                        kind="saturated_activations",
                        severity="warning",
                        message=f"Saturated {blk.label} outputs (mean={out0.mean:.3f}, std={out0.std:.2e}).",
                    )
                )

        # 3. Collect per-block gradient norms for vanishing/exploding detection
        if b_snap.gradients:
            sq = sum((g.stats.l2_norm or 0.0) ** 2 for g in b_snap.gradients.values() if g.stats.l2_norm is not None)
            norm = math.sqrt(sq)
            if norm > 0.0:
                grad_norms.append((blk, norm))

    if grad_norms:
        median_norm = statistics.median(n for _, n in grad_norms)
        for blk, norm in grad_norms:
            if norm < 1e-7 or (median_norm > 1e-6 and norm / median_norm < 1e-4):
                findings.append(
                    HealthFinding(
                        block_id=blk.id,
                        qualified_name=blk.qualified_name,
                        kind="vanishing_gradient",
                        severity="warning",
                        message=f"Vanishing gradient norm ({norm:.2e}; median {median_norm:.2e}).",
                    )
                )
            elif norm > 1e3 or (median_norm > 0.0 and norm / median_norm > 1e4):
                findings.append(
                    HealthFinding(
                        block_id=blk.id,
                        qualified_name=blk.qualified_name,
                        kind="exploding_gradient",
                        severity="warning",
                        message=f"Exploding gradient norm ({norm:.2e}; median {median_norm:.2e}).",
                    )
                )

    return tuple(findings)


__all__ = [
    "CorpusDiff",
    "HealthFinding",
    "RepeatedBlockGroup",
    "detect_repeated_groups",
    "diagnose_snapshot",
    "diff_corpus",
    "estimate_block_compute",
    "estimate_corpus_compute",
]
