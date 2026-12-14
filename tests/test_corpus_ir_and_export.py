"""Core (torch-free) tests for mlektic.corpus IR, depth policies, snapshots, and HTML export."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mlektic.corpus import (
    DEFAULT_CORPUS_THEME,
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
    available_corpus_themes,
    compute_layout,
    export_corpus_html,
    export_corpus_json,
    export_corpus_latex,
    export_corpus_markdown,
    render_corpus_html,
    resolve_corpus_theme,
)


def _sample_graph() -> MathGraph:
    in_meta = TensorMeta(shape=(2, 4), dtype="float32")
    mid_meta = TensorMeta(shape=(2, 4), dtype="float32")
    spec = lambda sym: MathSpec(  # noqa: E731
        domain_map=r"\mathbb{R}^{2\times 4} \longrightarrow \mathbb{R}^{2\times 4}",
        symbolic=sym,
        instantiated=sym,
        backward=r"\nabla_{\mathbf{x}}\mathcal{L}",
        math_status="specialized",
    )
    blocks = (
        MathBlock(
            id="in_0",
            name="x",
            qualified_name="input.x",
            kind="input",
            role="input",
            label="Input",
            parent_id=None,
            children_ids=(),
            depth=0,
            outputs=(in_meta,),
            math=spec(r"\mathbf{x}"),
        ),
        MathBlock(
            id="root",
            name="Net",
            qualified_name="Net",
            kind="root",
            role="module",
            label="Net",
            parent_id=None,
            children_ids=("encoder", "head"),
            depth=0,
            inputs=(in_meta,),
            outputs=(mid_meta,),
            math=spec(r"\operatorname{Head}(\operatorname{Encoder}(\mathbf{x}))"),
        ),
        MathBlock(
            id="encoder",
            name="encoder",
            qualified_name="encoder",
            kind="module",
            role="module",
            label="Encoder",
            parent_id="root",
            children_ids=("enc_b0", "enc_b1"),
            depth=1,
            inputs=(in_meta,),
            outputs=(mid_meta,),
            math=spec(r"\operatorname{B}_1(\operatorname{B}_0(\mathbf{x}))"),
        ),
        MathBlock(
            id="enc_b0",
            name="block0",
            qualified_name="encoder.block0",
            kind="module",
            role="module",
            label="ResBlock",
            parent_id="encoder",
            children_ids=("b0_lin", "b0_relu"),
            depth=2,
            inputs=(in_meta,),
            outputs=(mid_meta,),
            math=spec(r"\operatorname{ReLU}(W_0 \mathbf{x})"),
        ),
        MathBlock(
            id="b0_lin",
            name="lin",
            qualified_name="encoder.block0.lin",
            kind="module",
            role="learnable",
            label="Linear",
            parent_id="enc_b0",
            children_ids=(),
            depth=3,
            module_type="Linear",
            inputs=(in_meta,),
            outputs=(mid_meta,),
            parameters=(ParameterMeta(name="weight", shape=(4, 4), dtype="float32", trainable=True, numel=16),),
            math=spec(r"\mathbf{x}W_0^{\mathsf{T}}"),
        ),
        MathBlock(
            id="b0_relu",
            name="act",
            qualified_name="encoder.block0.act",
            kind="module",
            role="activation",
            label="ReLU",
            parent_id="enc_b0",
            children_ids=(),
            depth=3,
            module_type="ReLU",
            inputs=(mid_meta,),
            outputs=(mid_meta,),
            math=spec(r"\max(0, \mathbf{z})"),
        ),
        MathBlock(
            id="enc_b1",
            name="block1",
            qualified_name="encoder.block1",
            kind="module",
            role="module",
            label="ResBlock",
            parent_id="encoder",
            children_ids=("b1_lin",),
            depth=2,
            inputs=(mid_meta,),
            outputs=(mid_meta,),
            math=spec(r"W_1 \mathbf{h}"),
        ),
        MathBlock(
            id="b1_lin",
            name="lin",
            qualified_name="encoder.block1.lin",
            kind="module",
            role="learnable",
            label="Linear",
            parent_id="enc_b1",
            children_ids=(),
            depth=3,
            module_type="Linear",
            inputs=(mid_meta,),
            outputs=(mid_meta,),
            math=spec(r"\mathbf{h}W_1^{\mathsf{T}}"),
        ),
        MathBlock(
            id="head",
            name="head",
            qualified_name="head",
            kind="module",
            role="learnable",
            label="Linear",
            parent_id="root",
            children_ids=(),
            depth=1,
            module_type="Linear",
            inputs=(mid_meta,),
            outputs=(mid_meta,),
            math=spec(r"\mathbf{h}W_{\text{head}}^{\mathsf{T}}"),
        ),
        MathBlock(
            id="out_0",
            name="output",
            qualified_name="output",
            kind="output",
            role="output",
            label="Output",
            parent_id=None,
            children_ids=(),
            depth=0,
            inputs=(mid_meta,),
            outputs=(mid_meta,),
            math=spec(r"\hat{\mathbf{y}}"),
        ),
    )
    edges = (
        MathEdge(id="e0", source="in_0", target="b0_lin", tensor=in_meta),
        MathEdge(id="e1", source="b0_lin", target="b0_relu", tensor=mid_meta),
        MathEdge(id="e2", source="b0_relu", target="b1_lin", tensor=mid_meta),
        MathEdge(id="e3", source="b1_lin", target="head", tensor=mid_meta),
        MathEdge(id="e4", source="head", target="out_0", tensor=mid_meta),
    )
    return MathGraph(
        root_id="root",
        blocks=blocks,
        edges=edges,
        input_ids=("in_0",),
        output_ids=("out_0",),
        provenance=CaptureProvenance(
            backend="synthetic",
            kind="hierarchical",
            subject_name="Net",
            torch_version="none",
            max_capture_depth=None,
            exact_for_input=True,
            includes_functional_ops=True,
            includes_dynamic_control_flow=False,
        ),
    )


def test_import_corpus_does_not_eagerly_import_torch():
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys; import mlektic.corpus; "
        "assert 'torch' not in sys.modules, 'torch imported eagerly!'"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_depth_policy_global_and_per_block_expansion():
    graph = _sample_graph()
    assert graph.max_depth() == 3

    p0 = DepthPolicy(default_depth=0)
    assert p0.initial_expanded_ids(graph) == ()
    vis0, edges0 = graph.visible_subgraph(p0.initial_expanded_ids(graph))
    assert {b.id for b in vis0} == {"in_0", "root", "out_0"}
    assert [(e.source, e.target) for e in edges0] == [("in_0", "root"), ("root", "out_0")]

    p1 = DepthPolicy(default_depth=1)
    assert p1.initial_expanded_ids(graph) == ("root",)
    vis1, edges1 = graph.visible_subgraph(p1.initial_expanded_ids(graph))
    assert {b.id for b in vis1} == {"in_0", "root", "encoder", "head", "out_0"}
    assert {(e.source, e.target) for e in edges1} == {
        ("in_0", "encoder"),
        ("encoder", "head"),
        ("head", "out_0"),
    }

    # Per-block override: expand encoder.block0 by 1 (reveals b0_lin, b0_relu) while keeping block1 collapsed
    p_custom = DepthPolicy(default_depth=1, per_block={"encoder.block0": 1})
    expanded = p_custom.initial_expanded_ids(graph)
    assert "root" in expanded
    assert "encoder" in expanded
    assert "enc_b0" in expanded
    assert "enc_b1" not in expanded
    vis_c, edges_c = graph.visible_subgraph(expanded)
    assert {"b0_lin", "b0_relu", "enc_b1", "head"}.issubset({b.id for b in vis_c})
    assert ("b0_relu", "enc_b1") in {(e.source, e.target) for e in edges_c}
    assert ("enc_b1", "head") in {(e.source, e.target) for e in edges_c}


def test_snapshot_book_diff_and_html_export_round_trip(tmp_path):
    graph = _sample_graph()
    stat_a = TensorStats(
        shape=(4, 4),
        dtype="float32",
        numel=16,
        min=-1.0,
        max=1.0,
        mean=0.0,
        std=0.5,
        l2_norm=2.0,
        zero_fraction=0.0,
        has_nan=False,
        has_inf=False,
    )
    stat_b = TensorStats(
        shape=(4, 4),
        dtype="float32",
        numel=16,
        min=-1.5,
        max=1.5,
        mean=0.25,
        std=0.75,
        l2_norm=3.5,
        zero_fraction=0.0,
        has_nan=False,
        has_inf=False,
    )
    snap_a = MathSnapshot(
        id="snap_0",
        tag="init",
        stage="init",
        step=0,
        loss=1.25,
        blocks={
            "b0_lin": BlockSnapshot(
                block_id="b0_lin",
                outputs=(TensorSnapshot("out_0", stat_a),),
                parameters={"weight": TensorSnapshot("weight", stat_a)},
            )
        },
    )
    snap_b = MathSnapshot(
        id="snap_1",
        tag="final",
        stage="final",
        step=10,
        loss=0.15,
        blocks={
            "b0_lin": BlockSnapshot(
                block_id="b0_lin",
                outputs=(TensorSnapshot("out_0", stat_b),),
                parameters={"weight": TensorSnapshot("weight", stat_b)},
            )
        },
    )
    book = SnapshotBook(snapshots=(snap_a, snap_b))
    diff = book.diff("init", "final")
    assert math.isclose(diff["loss_delta"], -1.10, rel_tol=1e-6)
    assert diff["step_delta"] == 10
    assert math.isclose(diff["blocks"]["b0_lin"]["total_param_norm_delta"], 1.5, rel_tol=1e-6)

    doc = MathCorpusDocument(
        title="Demo </script> Net",
        graph=graph,
        initial_expanded_ids=("root",),
        depth_policy=DepthPolicy(default_depth=1).to_dict(),
        snapshots=book,
        global_math=GlobalMathSummary(
            forward_tex=r"\hat{\mathbf{y}} = f_\Theta(\mathbf{x})",
            objective_tex=r"\mathcal{L} = \mathrm{MSE}",
            optimizer_tex=r"\Theta_{t+1} = \Theta_t - \eta\mathbf{g}_t",
            scheduler_tex=None,
            total_parameters=16,
            trainable_parameters=16,
        ),
    )

    html = render_corpus_html(doc)
    assert DEFAULT_CORPUS_THEME == "davinci"
    assert doc.theme == "davinci"
    assert 'class="skin-davinci"' in html
    assert "#e9dbb8" in html
    assert "#9a3a24" in html
    assert "MLECTIC" not in html
    assert "MLEKTIC CORPUS" in html
    assert "katex" in html.lower()
    for ui_token in (
        "flow-mode-switch",
        "abstraction-switch",
        "step-next-btn",
        "step-readout",
        "backward-banner",
        "container-margin-bracket",
        "folio-fold",
        "copy-tex-btn",
        "spark-dot",
    ):
        assert ui_token in html
    assert r"Demo <\/script> Net" in html
    match = re.search(r'<script id="corpus-data" type="application/json">(.*?)</script>', html, re.S)
    assert match is not None
    parsed = json.loads(match.group(1).replace(r"<\/", "</"))
    assert parsed["schema_version"] == 1
    assert parsed["title"] == "Demo </script> Net"
    assert len(parsed["snapshots"]["snapshots"]) == 2

    themes_match = re.search(r'<script id="corpus-themes" type="application/json">(.*?)</script>', html, re.S)
    assert themes_match is not None
    themes_payload = json.loads(themes_match.group(1).replace(r"<\/", "</"))
    expected_skins = ("davinci", "editorial", "blueprint", "chalkboard", "dusk", "aurora", "ember", "lumen")
    assert tuple(available_corpus_themes()) == expected_skins
    assert set(expected_skins).issubset(themes_payload.keys())
    for skin_name in expected_skins:
        skin_html = render_corpus_html(doc, theme=skin_name)
        assert f'class="skin-{skin_name}"' in skin_html

    assert resolve_corpus_theme(None) == "davinci"
    with pytest.raises(ValueError, match="Unknown theme"):
        render_corpus_html(doc, theme="nonexistent_skin")

    html_path = export_corpus_html(doc, tmp_path / "out.html")
    tex_path = export_corpus_latex(doc, tmp_path / "out.tex")
    md_path = export_corpus_markdown(doc, tmp_path / "out.md")
    json_path = export_corpus_json(doc, tmp_path / "out.json")
    assert html_path.exists() and tex_path.exists() and md_path.exists() and json_path.exists()
    assert r"\section*{Demo </script> Net}" in tex_path.read_text(encoding="utf-8")
    assert "# Demo </script> Net" in md_path.read_text(encoding="utf-8")

    layout = compute_layout(graph.blocks, graph.edges)
    assert set(layout) == {b.id for b in graph.blocks}
