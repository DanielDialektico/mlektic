"""Deterministic hierarchical DAG layout engine for MathGraph blocks."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Sequence

from .ir import MathBlock, MathEdge


def compute_layout(
    blocks: Sequence[MathBlock],
    edges: Sequence[MathEdge],
    *,
    node_width: float = 220.0,
    node_height: float = 86.0,
    x_gap: float = 80.0,
    y_gap: float = 36.0,
) -> Dict[str, Dict[str, float]]:
    """Compute non-overlapping 2D coordinates for a flat or projected block graph.

    Args:
        blocks: Visible sequence of :class:`MathBlock` nodes to arrange.
        edges: Visible sequence of :class:`MathEdge` connections between blocks.
        node_width: Fixed pixel width assigned to each laid-out node box.
        node_height: Fixed pixel height assigned to each laid-out node box.
        x_gap: Horizontal spacing between topological ranks.
        y_gap: Vertical spacing between sibling blocks within a rank.

    Returns:
        Mapping from block ID to coordinate dictionaries containing ``x``,
        ``y``, ``width``, ``height``, and ``rank``.
    """
    if not blocks:
        return {}
    block_ids = [block.id for block in blocks]
    block_set = set(block_ids)

    incoming: Dict[str, set[str]] = {bid: set() for bid in block_ids}
    outgoing: Dict[str, List[str]] = defaultdict(list)
    for edge in edges:
        if edge.source not in block_set or edge.target not in block_set or edge.source == edge.target:
            continue
        if edge.target not in outgoing[edge.source]:
            outgoing[edge.source].append(edge.target)
        incoming[edge.target].add(edge.source)

    ranks: Dict[str, int] = {bid: 0 for bid in block_ids}
    indegree = {bid: len(srcs) for bid, srcs in incoming.items()}
    queue = deque(bid for bid in block_ids if indegree[bid] == 0)
    processed = set()
    while queue:
        src = queue.popleft()
        processed.add(src)
        for tgt in outgoing[src]:
            ranks[tgt] = max(ranks[tgt], ranks[src] + 1)
            indegree[tgt] -= 1
            if indegree[tgt] == 0:
                queue.append(tgt)
    for bid in block_ids:
        if bid not in processed:
            ranks[bid] = max(ranks.values(), default=0) + 1

    columns: Dict[int, List[str]] = defaultdict(list)
    for bid in block_ids:
        columns[ranks[bid]].append(bid)

    # Order within each rank using 3 bidirectional (top-down + bottom-up) barycenter sweeps
    # to reduce edge crossings in branched and residual DAGs while staying deterministic.
    block_order = {bid: idx for idx, bid in enumerate(block_ids)}
    rank_keys = sorted(columns)
    row_index: Dict[str, float] = {
        bid: float(idx) for col in columns.values() for idx, bid in enumerate(col)
    }

    for _sweep in range(3):
        for rank in rank_keys[1:]:
            col = columns[rank]
            col.sort(
                key=lambda bid: (
                    sum(row_index.get(src, 0.0) for src in incoming[bid]) / max(len(incoming[bid]), 1)
                    if incoming[bid]
                    else row_index[bid],
                    block_order[bid],
                )
            )
            for idx, bid in enumerate(col):
                row_index[bid] = float(idx)

        for rank in reversed(rank_keys[:-1]):
            col = columns[rank]
            col.sort(
                key=lambda bid: (
                    sum(row_index.get(tgt, 0.0) for tgt in outgoing[bid]) / max(len(outgoing[bid]), 1)
                    if outgoing[bid]
                    else row_index[bid],
                    block_order[bid],
                )
            )
            for idx, bid in enumerate(col):
                row_index[bid] = float(idx)

    max_rows = max((len(col) for col in columns.values()), default=1)
    total_height = max_rows * node_height + max(0, max_rows - 1) * y_gap

    positions: Dict[str, Dict[str, float]] = {}
    for rank, col in sorted(columns.items()):
        col_height = len(col) * node_height + max(0, len(col) - 1) * y_gap
        start_y = (total_height - col_height) / 2.0
        x = 40.0 + rank * (node_width + x_gap)
        for idx, bid in enumerate(col):
            y = 40.0 + start_y + idx * (node_height + y_gap)
            positions[bid] = {
                "x": round(x, 2),
                "y": round(y, 2),
                "width": node_width,
                "height": node_height,
                "rank": float(rank),
            }
    return positions


__all__ = ["compute_layout"]
