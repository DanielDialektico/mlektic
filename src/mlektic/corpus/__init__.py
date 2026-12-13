"""Hierarchical PyTorch mathematical corpus capture, snapshots, and HTML viewer."""

from __future__ import annotations

from .capture import capture_math_graph, math_scope
from .composer import build_global_math, compose_block_math
from .corpus import CORPUS_REGISTRY, MathBlockDefinition, MathCorpusRegistry, register_math_block
from .depth import DepthPolicy
from .exporter import (
    display_corpus_html,
    export_corpus_html,
    export_corpus_json,
    export_corpus_latex,
    export_corpus_markdown,
    render_corpus_html,
)
from .ir import (
    BlockSnapshot,
    CaptureProvenance,
    GlobalMathSummary,
    MathBlock,
    MathCorpusDocument,
    MathEdge,
    MathGraph,
    MathSnapshot,
    MathSpec,
    ParameterMeta,
    SnapshotBook,
    TensorMeta,
    TensorSnapshot,
    TensorStats,
)
from .layout import compute_layout
from .snapshots import (
    MathObserver,
    SnapshotConfig,
    build_math_corpus,
    capture_snapshot,
    snapshots_from_recorder,
)
from .themes import DEFAULT_CORPUS_THEME, available_corpus_themes, resolve_corpus_theme

__all__ = [
    "BlockSnapshot",
    "CORPUS_REGISTRY",
    "CaptureProvenance",
    "DEFAULT_CORPUS_THEME",
    "DepthPolicy",
    "GlobalMathSummary",
    "MathBlock",
    "MathBlockDefinition",
    "MathCorpusDocument",
    "MathCorpusRegistry",
    "MathEdge",
    "MathGraph",
    "MathObserver",
    "MathSnapshot",
    "MathSpec",
    "ParameterMeta",
    "SnapshotBook",
    "SnapshotConfig",
    "TensorMeta",
    "TensorSnapshot",
    "TensorStats",
    "available_corpus_themes",
    "build_global_math",
    "build_math_corpus",
    "capture_math_graph",
    "capture_snapshot",
    "compose_block_math",
    "compute_layout",
    "display_corpus_html",
    "export_corpus_html",
    "export_corpus_json",
    "export_corpus_latex",
    "export_corpus_markdown",
    "math_scope",
    "register_math_block",
    "render_corpus_html",
    "resolve_corpus_theme",
    "snapshots_from_recorder",
]
