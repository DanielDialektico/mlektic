"""Global and per-block depth policies for hierarchical capture and rendering."""

from __future__ import annotations

import fnmatch
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from .ir import MathBlock, MathGraph


@dataclass(frozen=True)
class DepthPolicy:
    """Control how deep each PyTorch block is traced and initially expanded.

    Args:
        default_depth: Initial visual expansion depth (``0`` collapses the root,
            ``1`` shows top-level blocks, ``"all"`` or ``"leaf"`` expands all
            captured blocks).
        max_capture_depth: Maximum nesting depth traced during capture. ``None``
            captures the full module hierarchy so the HTML viewer can drill down
            interactively into any block.
        per_block: Optional overrides mapping block ``qualified_name``, glob
            pattern, or ``module_type`` to a relative expansion depth ``k``
            within that block's subtree (``0`` keeps the block collapsed).
        expand_primitives: When ``True``, trace inside compound ``torch.nn``
            primitives such as ``MultiheadAttention`` or ``TransformerEncoderLayer``.
    """

    default_depth: int | str = 1
    max_capture_depth: int | None = None
    per_block: Mapping[str, int] = field(default_factory=dict)
    expand_primitives: bool = False

    def __post_init__(self) -> None:
        """Validate depth arguments."""
        if isinstance(self.default_depth, bool):
            raise TypeError("default_depth must be a non-negative int, 'all', or 'leaf'.")
        if isinstance(self.default_depth, int):
            if self.default_depth < 0:
                raise ValueError("default_depth must be non-negative.")
        elif isinstance(self.default_depth, str):
            if self.default_depth not in {"all", "leaf"}:
                raise ValueError("String default_depth must be 'all' or 'leaf'.")
        else:
            raise TypeError("default_depth must be a non-negative int, 'all', or 'leaf'.")

        if self.max_capture_depth is not None:
            if isinstance(self.max_capture_depth, bool) or not isinstance(self.max_capture_depth, int):
                raise TypeError("max_capture_depth must be an integer or None.")
            if self.max_capture_depth < 0:
                raise ValueError("max_capture_depth must be non-negative.")

        normalized: Dict[str, int] = {}
        for key, value in dict(self.per_block).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"per_block[{key!r}] must be a non-negative integer, got {value!r}.")
            normalized[str(key)] = int(value)
        object.__setattr__(self, "per_block", normalized)

    def _match_override(self, block: MathBlock) -> Optional[int]:
        """Return explicit relative expansion override for *block* if configured."""
        if not self.per_block:
            return None
        if block.qualified_name in self.per_block:
            return self.per_block[block.qualified_name]
        if block.name in self.per_block:
            return self.per_block[block.name]
        for pattern, depth_value in self.per_block.items():
            if any(char in pattern for char in "*?[") and fnmatch.fnmatchcase(block.qualified_name, pattern):
                return depth_value
        if block.module_type and block.module_type in self.per_block:
            return self.per_block[block.module_type]
        return None

    def target_depth_for(self, block: MathBlock, graph: MathGraph) -> int | None:
        """Return the maximum expansion depth allowed within *block*'s subtree.

        Returns ``None`` when expansion is unlimited (e.g., ``default_depth='all'``).
        """
        override = self._match_override(block)
        if override is not None:
            return block.depth + override

        mapping = graph.block_map()
        for ancestor_id in graph.ancestors_of(block.id):
            ancestor = mapping.get(ancestor_id)
            if ancestor is None:
                continue
            ancestor_override = self._match_override(ancestor)
            if ancestor_override is not None:
                return ancestor.depth + ancestor_override

        if isinstance(self.default_depth, str):
            return None
        return self.default_depth

    def initial_expanded_ids(self, graph: MathGraph) -> Tuple[str, ...]:
        """Compute composite block IDs initially expanded under this policy."""
        mapping = graph.block_map()
        required_ancestors: Set[str] = set()
        if self.per_block:
            for block in graph.blocks:
                override = self._match_override(block)
                if override is not None and override > 0:
                    for ancestor_id in graph.ancestors_of(block.id):
                        ancestor = mapping.get(ancestor_id)
                        if ancestor is None:
                            continue
                        if self._match_override(ancestor) == 0:
                            break
                        required_ancestors.add(ancestor_id)

        expanded: List[str] = []
        expanded_set: Set[str] = set()

        def visit(block_id: str) -> None:
            block = mapping.get(block_id)
            if block is None or not block.is_composite:
                return
            limit = self.target_depth_for(block, graph)
            should_expand = (limit is None or block.depth < limit) or (block.id in required_ancestors)
            if should_expand and block.id not in expanded_set:
                expanded_set.add(block.id)
                expanded.append(block.id)
                for child_id in block.children_ids:
                    visit(child_id)

        visit(graph.root_id)
        return tuple(expanded)

    def should_trace_into(
        self,
        qualified_name: str,
        module_type: str | None,
        depth: int,
        is_torch_primitive: bool,
    ) -> bool:
        """Return whether capture should descend into a module at *depth*."""
        if self.max_capture_depth is not None and depth >= self.max_capture_depth:
            return False
        if is_torch_primitive and not self.expand_primitives:
            return False
        if (
            qualified_name in self.per_block
            and self.per_block[qualified_name] == 0
            and self.max_capture_depth is not None
        ):
            # Even if per_block keeps it collapsed initially, only skip tracing
            # if max_capture_depth is capped; otherwise keep children for interactive drill-down.
            return False
        if module_type and module_type in self.per_block and self.per_block[module_type] == 0:
            if self.max_capture_depth is not None:
                return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the policy for embedding inside ``MathCorpusDocument``."""
        return asdict(self)


def normalize_depth_policy(depth: DepthPolicy | int | str | None) -> DepthPolicy:
    """Coerce an optional int, string, or ``DepthPolicy`` into a ``DepthPolicy``."""
    if depth is None:
        return DepthPolicy()
    if isinstance(depth, DepthPolicy):
        return depth
    return DepthPolicy(default_depth=depth)


__all__ = ["DepthPolicy", "normalize_depth_policy"]
