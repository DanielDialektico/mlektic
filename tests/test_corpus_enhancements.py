"""Tests for mlektic.corpus enhancements (diffs, folding, compute, health, exports, registry)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from mlektic.corpus import (
    BlockSnapshot,
    CaptureProvenance,
    DepthPolicy,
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
    compute_layout,
    detect_repeated_groups,
    diagnose_snapshot,
    diff_corpus,
    estimate_block_compute,
    estimate_corpus_compute,
    export_corpus_latex,
    render_corpus_html,
)


def _spec(sym: str, bwd: str = r"\nabla_x \mathcal{L}") -> MathSpec:
    return MathSpec(
        domain_map=r"\mathbb{R}^{2\times 4}\to\mathbb{R}^{2\times 4}",
        symbolic=sym,
        instantiated=sym,
        backward=bwd,
        math_status="specialized",
    )


def _stats(
    *,
    numel: int = 8,
    mean: float | None = 0.0,
    std: float | None = 1.0,
    l2: float | None = 1.0,
    zero_frac: float = 0.0,
    has_nan: bool = False,
    has_inf: bool = False,
) -> TensorStats:
    return TensorStats(
        shape=(2, 4),
        dtype="float32",
        numel=numel,
        min=-1.0,
        max=1.0,
        mean=mean,
        std=std,
        l2_norm=l2,
        zero_fraction=zero_frac,
        has_nan=has_nan,
        has_inf=has_inf,
    )


def _build_repeated_doc(*, title: str = "Stack", with_extra: bool = False) -> MathCorpusDocument:
    meta = TensorMeta(shape=(2, 4), dtype="float32")
    w = ParameterMeta(name="weight", shape=(4, 4), dtype="float32", trainable=True, numel=16)
    blocks = [
        MathBlock(
            id="root", name="Net", qualified_name="Net", kind="root", role="module", label="Net",
            parent_id=None, children_ids=("b0", "b1", "b2", "act") if with_extra else ("b0", "b1", "b2"),
            depth=0, inputs=(meta,), outputs=(meta,), math=_spec("f(x)"),
        ),
        MathBlock(
            id="b0", name="b0", qualified_name="layers.0", kind="module", role="learnable", label="Linear",
            module_type="Linear", parent_id="root", children_ids=(), depth=1,
            inputs=(meta,), outputs=(meta,), parameters=(w,), math=_spec("xW_0^T"),
        ),
        MathBlock(
            id="b1", name="b1", qualified_name="layers.1", kind="module", role="learnable", label="Linear",
            module_type="Linear", parent_id="root", children_ids=(), depth=1,
            inputs=(meta,), outputs=(meta,), parameters=(w,), math=_spec("xW_1^T"),
        ),
        MathBlock(
            id="b2", name="b2", qualified_name="layers.2", kind="module", role="learnable", label="Linear",
            module_type="Linear", parent_id="root", children_ids=(), depth=1,
            inputs=(meta,), outputs=(meta,), parameters=(w,), math=_spec("xW_2^T"),
        ),
    ]
    edges = [
        MathEdge(id="e0", source="b0", target="b1", tensor=meta),
        MathEdge(id="e1", source="b1", target="b2", tensor=meta),
    ]
    if with_extra:
        blocks.append(
            MathBlock(
                id="act", name="act", qualified_name="act", kind="module", role="activation", label="Sigmoid",
                module_type="Sigmoid", parent_id="root", children_ids=(), depth=1,
                inputs=(meta,), outputs=(meta,), math=_spec(r"\sigma(x)"),
            )
        )
        edges.append(MathEdge(id="e2", source="b2", target="act", tensor=meta))
    graph = MathGraph(
        root_id="root",
        blocks=tuple(blocks),
        edges=tuple(edges),
        input_ids=(),
        output_ids=(),
        provenance=CaptureProvenance(
            backend="synthetic", kind="hierarchical", subject_name="Net", torch_version="none",
            max_capture_depth=None, exact_for_input=True, includes_functional_ops=False,
            includes_dynamic_control_flow=False,
        ),
    )
    snap = MathSnapshot(
        id="s0",
        tag="final",
        stage="eval",
        step=10,
        loss=0.5,
        blocks={
            "b0": BlockSnapshot(
                block_id="b0",
                outputs=(TensorSnapshot("out", _stats(has_nan=True)),),
                gradients={"weight": TensorSnapshot("weight", _stats(l2=1e-9))},
            ),
            "b1": BlockSnapshot(
                block_id="b1",
                outputs=(TensorSnapshot("out", _stats(l2=2.0)),),
                gradients={"weight": TensorSnapshot("weight", _stats(l2=5e3))},
            ),
            "b2": BlockSnapshot(
                block_id="b2",
                outputs=(TensorSnapshot("out", _stats(l2=1.0)),),
                gradients={"weight": TensorSnapshot("weight", _stats(l2=1.0))},
            ),
        },
    )
    if with_extra:
        snap.blocks["act"] = BlockSnapshot(
            block_id="act",
            outputs=(TensorSnapshot("out", _stats(mean=0.98, std=1e-4)),),
        )
    return MathCorpusDocument(
        title=title,
        graph=graph,
        initial_expanded_ids=("root",),
        depth_policy=DepthPolicy(default_depth=1).to_dict(),
        snapshots=SnapshotBook(snapshots=(snap,)),
        global_math=GlobalMathSummary(
            forward_tex="f(x)", objective_tex="MSE", optimizer_tex=None, scheduler_tex=None,
            total_parameters=48, trainable_parameters=48,
        ),
    )


def test_diff_corpus_detects_added_removed_and_modified_blocks():
    doc_a = _build_repeated_doc(title="Before", with_extra=False)
    doc_b = _build_repeated_doc(title="After", with_extra=True)
    diff = diff_corpus(doc_a, doc_b)
    assert [b["qualified_name"] for b in diff.added_blocks] == ["act"]
    assert diff.removed_blocks == ()
    assert "act" in diff.summary()
    assert "# Architecture Diff" in diff.to_markdown()
    assert diff.to_dict()["after_title"] == "After"


def test_repeated_groups_compute_budget_and_document_helpers():
    doc = _build_repeated_doc(with_extra=True)
    groups = detect_repeated_groups(doc.graph)
    assert len(groups) == 1
    assert groups[0].count == 3
    assert groups[0].label == "Linear"

    budget = estimate_corpus_compute(doc.graph)
    assert budget["total_macs"] == 3 * 8 * 4
    assert budget["total_flops"] == 3 * (2 * 8 * 4) + 8
    assert estimate_block_compute(doc.graph.blocks[1])["activation_bytes"] == 8 * 4

    assert len(doc.find("layers")) == 3
    assert "Estimated compute:" in doc.summary()
    assert "Repeated runs: Linear x3" in doc.summary()
    assert "layers.0" in doc.explain("layers.0")
    with pytest.raises(KeyError, match="missing_block"):
        doc.explain("missing_block")


def test_diagnose_snapshot_flags_nan_saturated_and_gradients():
    doc = _build_repeated_doc(with_extra=True)
    findings = diagnose_snapshot(doc.graph, doc.snapshots.snapshots[0])
    kinds = {f.kind for f in findings}
    assert "nan_or_inf" in kinds
    assert "saturated_activations" in kinds
    assert "vanishing_gradient" in kinds
    assert "exploding_gradient" in kinds

    dead_meta = TensorMeta(shape=(2, 4), dtype="float32")
    dead_graph = MathGraph(
        root_id="r",
        blocks=(
            MathBlock(
                id="r", name="relu", qualified_name="relu", kind="root", role="activation", label="ReLU",
                parent_id=None, children_ids=(), depth=0, inputs=(dead_meta,), outputs=(dead_meta,),
                math=_spec("ReLU(x)"),
            ),
        ),
        edges=(),
        input_ids=(),
        output_ids=(),
        provenance=doc.graph.provenance,
    )
    dead_snap = MathSnapshot(
        id="d0", tag="d", stage="train", step=1,
        blocks={"r": BlockSnapshot(block_id="r", outputs=(TensorSnapshot("out", _stats(zero_frac=0.99)),))},
    )
    assert any(f.kind == "dead_activations" for f in diagnose_snapshot(dead_graph, dead_snap))


def test_standalone_latex_offline_katex_and_viewer_tokens(tmp_path: Path):
    doc = _build_repeated_doc(with_extra=True)
    tex = export_corpus_latex(doc, standalone=True)
    assert tex.startswith(r"\documentclass[11pt]{article}")
    assert r"\begin{document}" in tex and r"\end{document}" in tex

    katex_dir = tmp_path / "katex"
    katex_dir.mkdir()
    (katex_dir / "katex.min.css").write_text(".katex{color:inherit}", encoding="utf-8")
    (katex_dir / "katex.min.js").write_text("window.katex={renderToString:t=>t};", encoding="utf-8")
    offline_html = render_corpus_html(doc, katex_dir=katex_dir)
    assert "cdn.jsdelivr.net" not in offline_html
    assert 'id="katex-inline-css"' in offline_html

    for token in ("download-svg", "fold-repeat-btn", "anomalies-only-toggle", "corpus-analysis"):
        assert token in offline_html

    match = re.search(r'<script id="corpus-analysis" type="application/json">(.*?)</script>', offline_html, re.S)
    assert match is not None
    analysis = json.loads(match.group(1))
    assert analysis["compute"]["total_macs"] == 96
    assert analysis["repeated_groups"][0]["count"] == 3
    assert len(analysis["health_by_snapshot"]["s0"]) >= 3

    with pytest.raises(FileNotFoundError, match="katex_dir"):
        render_corpus_html(doc, katex_dir=tmp_path / "missing")


def test_bidirectional_layout_places_branched_dag_cleanly():
    meta = TensorMeta(shape=(2, 4), dtype="float32")
    ids = ("in", "a", "b", "c", "d", "out")
    blocks = tuple(
        MathBlock(
            id=bid, name=bid, qualified_name=bid, kind="module", role="operation", label=bid,
            parent_id=None, children_ids=(), depth=0, inputs=(meta,), outputs=(meta,), math=_spec("x"),
        )
        for bid in ids
    )
    edges = (
        MathEdge(id="e0", source="in", target="a", tensor=meta),
        MathEdge(id="e1", source="in", target="b", tensor=meta),
        MathEdge(id="e2", source="a", target="c", tensor=meta),
        MathEdge(id="e3", source="b", target="d", tensor=meta),
        MathEdge(id="e4", source="c", target="out", tensor=meta),
        MathEdge(id="e5", source="d", target="out", tensor=meta),
    )
    pos = compute_layout(blocks, edges)
    assert set(pos) == set(ids)
    assert pos["in"]["rank"] < pos["a"]["rank"] < pos["c"]["rank"] < pos["out"]["rank"]


def test_torch_registry_additions_substitutions_and_verify_vjp():
    torch = pytest.importorskip("torch")
    from torch import nn

    from mlektic.corpus import build_math_corpus
    from mlektic.corpus.corpus import CORPUS_REGISTRY

    for loss_obj in (nn.HuberLoss(delta=0.5), nn.CosineEmbeddingLoss(), nn.TripletMarginLoss()):
        _role, _label, spec = CORPUS_REGISTRY.describe_loss(loss_obj)
        assert spec.symbolic and spec.backward

    p = nn.Linear(4, 2)
    opt = torch.optim.SGD(p.parameters(), lr=0.01)
    s1 = torch.optim.lr_scheduler.LinearLR(opt, total_iters=4)
    s2 = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=10)
    s3 = torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[s1, torch.optim.lr_scheduler.StepLR(opt, 2)], milestones=[2]
    )
    for sched in (s1, s2, s3):
        _role, _label, spec = CORPUS_REGISTRY.describe_scheduler(sched)
        assert spec.symbolic and spec.backward

    net = nn.Sequential(nn.Linear(3, 3), nn.LayerNorm(3), nn.Softmax(dim=-1))
    x = torch.randn(2, 3)
    doc = build_math_corpus(net, x, depth="all", verify_vjp=True)
    snap = doc.snapshots.snapshots[0]
    assert snap.metadata["vjp_verification"]["status"] == "passed"

    ln_blk = doc.find("LayerNorm")[0]
    assert r"\mu=" in (snap.blocks[ln_blk.id].numeric_substitution_tex or "")
    sm_blk = doc.find("Softmax")[0]
    assert "softmax" in (snap.blocks[sm_blk.id].numeric_substitution_tex or "").lower()

    bn = nn.BatchNorm1d(3)
    bn.train()
    _, _, spec_train = CORPUS_REGISTRY.describe_module(bn, training=True)
    assert "train" in str(spec_train.hyperparameters.get("mode", ""))
    _, _, spec_eval = CORPUS_REGISTRY.describe_module(bn, training=False)
    assert "eval" in str(spec_eval.hyperparameters.get("mode", ""))
