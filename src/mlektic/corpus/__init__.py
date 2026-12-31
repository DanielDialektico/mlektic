"""Hierarchical PyTorch mathematical corpus capture, snapshots, and HTML viewer.

``mlektic.corpus`` turns any ``torch.nn.Module`` or pure PyTorch function
(together with optional loss function, optimizer, and LR scheduler) into a
hierarchical intermediate representation (:class:`MathGraph`), multi-granularity
LaTeX specifications (:class:`MathSpec`), point-in-time training/validation
photographs (:class:`MathObserver`, :class:`MathSnapshot`), and a standalone
interactive HTML/KaTeX codex viewer (:func:`export_corpus_html`).

Importing ``mlektic.corpus`` is PyTorch-free; ``torch`` is only imported lazily
when tracing graphs or capturing numerical snapshots.

Example:
    >>> from mlektic.corpus import build_math_corpus, export_corpus_html
    >>> doc = build_math_corpus(model, x_sample, loss_fn=criterion, optimizer=opt)
    >>> export_corpus_html(doc, "model_corpus.html")
"""

from __future__ import annotations

from .analysis import (
    CorpusDiff,
    HealthFinding,
    RepeatedBlockGroup,
    detect_repeated_groups,
    diagnose_snapshot,
    diff_corpus,
    estimate_block_compute,
    estimate_corpus_compute,
)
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
    "CorpusDiff",
    "DEFAULT_CORPUS_THEME",
    "DepthPolicy",
    "GlobalMathSummary",
    "HealthFinding",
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
    "RepeatedBlockGroup",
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
    "detect_repeated_groups",
    "diagnose_snapshot",
    "diff_corpus",
    "display_corpus_html",
    "estimate_block_compute",
    "estimate_corpus_compute",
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
