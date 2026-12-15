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


# ---------------------------------------------------------------------------
# Wave 1B: anti-"AI slop" flat UI regression tests (design_proposal.md §§ 2.1, 4.1, 4.2, 6.1)
# ---------------------------------------------------------------------------

_FLAT_SKINS = ("editorial", "davinci", "dark", "blueprint")
_SURFACE_TOKENS = (
    "--surface-card-bg",
    "--surface-control-bg",
    "--surface-control-hover",
    "--surface-node-inline",
    "--surface-drawer-bg",
    "--control-bg",
    "--control-hover",
    "--control-press",
    "--control-text",
    "--accent-fill",
    "--accent-fill-text",
    "--accent-hover",
    "--focus-ring",
    "--menu-bg",
    "--node-bg",
    "--node-bg-hover",
    "--node-bg-sel",
    "--node-terminal",
    "--node-inline",
    "--banner-bg",
    "--mathbox-bg",
    "--stamp-bg",
)
_HEX6 = re.compile(r"^#[0-9a-fA-F]{6}$")


def _viewer_asset(name: str) -> str:
    from importlib import resources

    return resources.files("mlektic.corpus.viewer").joinpath(name).read_text(encoding="utf-8")


def _css_rule(css: str, selector: str) -> str:
    match = re.search(r"^" + re.escape(selector) + r"\s*\{(.*?)\}", css, re.M | re.S)
    assert match is not None, f"CSS rule {selector!r} not found"
    return match.group(1)


def _relative_luminance(hex_color: str) -> float:
    def channel(c: int) -> float:
        v = c / 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def _contrast(a: str, b: str) -> float:
    la, lb = _relative_luminance(a), _relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _themes_payload(html: str) -> dict:
    match = re.search(r'<script id="corpus-themes" type="application/json">(.*?)</script>', html, re.S)
    assert match is not None
    return json.loads(match.group(1).replace(r"<\/", "</"))


def _inline_op_graph() -> MathGraph:
    """Embedding -> getattr-style inline op ``Attr (pos_ids)`` with a ``1 x 6`` output."""
    ids_meta = TensorMeta(shape=(1, 6), dtype="int64")
    emb_meta = TensorMeta(shape=(1, 6, 8), dtype="float32")
    spec = MathSpec(
        domain_map=r"\mathbb{Z}^{1\times 6} \longrightarrow \mathbb{Z}^{1\times 6}",
        symbolic=r"\mathbf{p}",
        instantiated=r"\mathbf{p}",
        backward=r"\nabla_{\mathbf{p}}\mathcal{L}",
        math_status="specialized",
    )
    blocks = (
        MathBlock(
            id="in_0", name="input_ids", qualified_name="input.input_ids", kind="input", role="input",
            label="Input", parent_id=None, children_ids=(), depth=0, outputs=(ids_meta,), math=spec,
        ),
        MathBlock(
            id="root", name="TinyEmbed", qualified_name="TinyEmbed", kind="root", role="module",
            label="TinyEmbed", parent_id=None, children_ids=("attr_pos", "emb"), depth=0,
            inputs=(ids_meta,), outputs=(emb_meta,), math=spec,
        ),
        MathBlock(
            id="attr_pos", name="pos_ids", qualified_name="pos_ids", kind="tensor_op", role="reshape",
            label="Attr (pos_ids)", parent_id="root", children_ids=(), depth=1,
            inputs=(ids_meta,), outputs=(ids_meta,), math=spec,
        ),
        MathBlock(
            id="emb", name="tok_emb", qualified_name="tok_emb", kind="module", role="embedding",
            label="Embedding", parent_id="root", children_ids=(), depth=1, module_type="Embedding",
            inputs=(ids_meta,), outputs=(emb_meta,),
            parameters=(ParameterMeta(name="weight", shape=(20, 8), dtype="float32", trainable=True, numel=160),),
            math=spec,
        ),
        MathBlock(
            id="out_0", name="output", qualified_name="output", kind="output", role="output",
            label="Output", parent_id=None, children_ids=(), depth=0,
            inputs=(emb_meta,), outputs=(emb_meta,), math=spec,
        ),
    )
    edges = (
        MathEdge(id="e0", source="in_0", target="attr_pos", tensor=ids_meta),
        MathEdge(id="e1", source="attr_pos", target="emb", tensor=ids_meta),
        MathEdge(id="e2", source="emb", target="out_0", tensor=emb_meta),
    )
    return MathGraph(
        root_id="root",
        blocks=blocks,
        edges=edges,
        input_ids=("in_0",),
        output_ids=("out_0",),
        provenance=CaptureProvenance(
            backend="synthetic", kind="flat", subject_name="TinyEmbed", torch_version="none",
            max_capture_depth=None, exact_for_input=True, includes_functional_ops=True,
            includes_dynamic_control_flow=False,
        ),
    )


def test_theme_payload_exposes_opaque_flat_surface_tokens_with_aa_contrast():
    from mlektic.corpus.themes import build_theme_registry_payload

    payload = build_theme_registry_payload()
    for name, skin in payload.items():
        css_vars = skin["css_vars"]
        for token in _SURFACE_TOKENS:
            assert token in css_vars, f"{name} missing {token}"
            assert _HEX6.match(css_vars[token]), f"{name} {token}={css_vars[token]!r} must be opaque hex"
        # WCAG AA (4.5:1) for control text on control fill / hover and for accent buttons.
        assert _contrast(css_vars["--control-text"], css_vars["--control-bg"]) >= 4.5, name
        assert _contrast(css_vars["--control-text"], css_vars["--control-hover"]) >= 4.5, name
        assert _contrast(css_vars["--accent-fill-text"], css_vars["--accent-fill"]) >= 4.5, name
        assert css_vars["--surface-control-bg"] == css_vars["--control-bg"]
        assert css_vars["--surface-control-hover"] == css_vars["--control-hover"]

    editorial = payload["editorial"]["css_vars"]
    assert editorial["--accent-fill"] == "#b44a34"
    assert editorial["--accent-fill-text"] == "#ffffff"
    assert editorial["--control-bg"] == "#e9e1d0"
    assert editorial["--surface-card-bg"] == "#fffdf8"
    davinci = payload["davinci"]["css_vars"]
    assert davinci["--control-bg"] == "#dcc89b"
    assert davinci["--control-hover"] == "#cfb882"
    assert davinci["--accent-hover"] == "#86311e"
    assert payload["dusk"]["css_vars"]["--control-bg"] == "#2b3240"
    assert payload["blueprint"]["css_vars"]["--control-bg"] == "#1a5a90"
    assert payload["blueprint"]["css_vars"]["--surface-node-inline"] == "#103d6b"


def test_viewer_css_controls_are_flat_without_colored_borders_or_side_bars():
    css = _viewer_asset("viewer.css")

    assert "node-spine" not in css
    assert "filter: brightness" not in css
    # No decorative vertical bars: every border-left is zeroed; the only border-right is the
    # neutral 1px structural hairline between the outline panel and the canvas.
    assert all(v.strip() == "0" for v in re.findall(r"border-left\s*:\s*([^;]+);", css))
    assert [v.strip() for v in re.findall(r"border-right\s*:\s*([^;]+);", css)] == ["1px solid var(--border)"]

    for selector in (
        ".control-item select, #search-input, #table-search-input",
        ".btn",
        ".nav-tab",
        ".tab-btn",
        ".seg-switch",
        ".seg-btn",
        ".dropdown-menu",
        ".copy-tex-btn",
        ".math-box",
        ".backward-banner",
        ".stamp",
        ".cartouche-bar",
        ".inspector-drawer",
        ".walkthrough-stepper",
        ".legend-swatch",
        ".ink-ramp",
    ):
        body = _css_rule(css, selector)
        assert re.search(r"(^|[;\s])border:\s*0;", body), f"{selector} must have border: 0"
        assert "border-bottom" not in body, f"{selector} must not use an underline border"

    assert "var(--surface-control-bg)" in _css_rule(css, ".btn")
    assert "var(--surface-control-hover)" in _css_rule(css, ".btn:hover")
    assert "var(--accent-fill)" in _css_rule(css, ".btn-accent")
    assert "var(--accent-hover)" in _css_rule(css, ".btn-accent:hover")
    assert "var(--surface-drawer-bg)" in _css_rule(css, ".inspector-drawer")
    assert "box-shadow: none" in _css_rule(css, ".dropdown-menu")
    assert "var(--surface-card-bg)" in _css_rule(css, ".node-plate")
    assert "stroke: none" in _css_rule(css, ".node-plate")
    assert "var(--surface-node-inline)" in _css_rule(css, ".node-plate--inline")
    # Keyboard accessibility is preserved via an outline (not a permanent border).
    assert "outline: 2px solid var(--accent);" in css
    assert "outline-offset: 2px;" in css
    assert ".btn:focus-visible" in css
    assert "prefers-reduced-motion" in css


def test_viewer_js_inline_silhouette_fix_keeps_shape_label_inside_box():
    js = _viewer_asset("viewer.js")

    # Root fix (§2.1): position objects carry isInline so Silhouette C is reachable.
    pos_line = re.search(r"pos\[id\]\s*=\s*\{([^}]*)\}", js)
    assert pos_line is not None
    assert "isInline: sz.isInline" in pos_line.group(1)
    assert "isInline: sz.isInline" in js

    # No vertical spine / rules / strokes left in node markup.
    for removed in ("node-spine", "node-rule-top", "node-rule-bottom", "node-sheet-wash",
                    "terminal-double-rule", "medallion-inner", "plumbing-underline", 'width="3.5"'):
        assert removed not in js, removed
    assert 'class="node-plate node-plate--inline"' in js
    assert 'class="node-plate node-plate--terminal"' in js
    assert "node-role-dot" in js

    # Geometry: inline ops get OP_H; their shape baseline is anchored to r.h with bottom padding.
    op_h = int(re.search(r"const OP_H = (\d+);", js).group(1))
    card_h = int(re.search(r"const CARD_H = (\d+);", js).group(1))
    assert "const yShapeC = r.y + r.h - 7;" in js
    shape_font_px = 9.5
    descender = 0.25 * shape_font_px
    y_shape_c = op_h - 7
    y_eq_c = 36
    assert y_shape_c + descender <= op_h - 4, "inline shape label must keep >= 4px bottom padding"
    assert y_shape_c - shape_font_px >= y_eq_c, "inline shape label must not overlap the equation line"

    # Defensive Silhouette D fix: bottom lines follow r.h; the path line is dropped in short boxes.
    assert "const yShape = r.y + r.h - 9;" in js
    assert "const showPath = r.h >= 72;" in js
    for h in (op_h, card_h):
        y_shape = h - 9
        assert y_shape + descender <= h, f"Silhouette D shape overflows a {h}px box"
    assert card_h - 9 == 69  # pixel-identical to the previous layout for normal cards


def test_attr_pos_ids_inline_op_exports_across_flat_skins():
    graph = _inline_op_graph()
    attr = next(b for b in graph.blocks if b.label == "Attr (pos_ids)")
    # Mirror of viewer.js isInlineOp(): no children, no parameters, non-structural role.
    structural = {"input", "output", "loss", "optimizer", "scheduler", "activation", "normalization",
                  "attention", "embedding", "recurrent", "merge"}
    assert not attr.children_ids and not attr.parameters and attr.role not in structural
    assert tuple(attr.outputs[0].shape) == (1, 6)

    doc = MathCorpusDocument(
        title="TinyEmbed",
        graph=graph,
        initial_expanded_ids=("root",),
        depth_policy=DepthPolicy(default_depth=1).to_dict(),
        snapshots=SnapshotBook(),
        global_math=GlobalMathSummary(
            forward_tex=r"\mathbf{h} = E[\mathbf{x}]",
            objective_tex=None,
            optimizer_tex=None,
            scheduler_tex=None,
            total_parameters=160,
            trainable_parameters=160,
        ),
    )
    for theme in _FLAT_SKINS:
        html = render_corpus_html(doc, theme=theme)
        canonical = resolve_corpus_theme(theme)
        assert f'class="skin-{canonical}"' in html
        assert "Attr (pos_ids)" in html
        assert "isInline: sz.isInline" in html
        assert "node-spine" not in html
        for token in ("--surface-control-bg", "--surface-card-bg", "--surface-node-inline",
                      "--surface-drawer-bg", "--surface-control-hover"):
            assert token in html
        css_vars = _themes_payload(html)[canonical]["css_vars"]
        assert _HEX6.match(css_vars["--surface-control-bg"])
    assert "#b44a34" in render_corpus_html(doc, theme="editorial")


def test_torch_sequential_exports_flat_html_across_skins(tmp_path):
    torch = pytest.importorskip("torch")
    from mlektic.corpus import build_math_corpus

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    doc = build_math_corpus(model, torch.randn(2, 4))
    for theme in _FLAT_SKINS:
        out = export_corpus_html(doc, tmp_path / f"seq_{theme}.html", theme=theme)
        html = out.read_text(encoding="utf-8")
        assert f'class="skin-{resolve_corpus_theme(theme)}"' in html
        assert "--surface-control-bg" in html
        assert "node-spine" not in html
        assert "isInline: sz.isInline" in html
