"""Self-contained interactive HTML, LaTeX, Markdown, and JSON exporters for MathCorpusDocument."""

from __future__ import annotations

import json
from html import escape
from importlib import resources
from pathlib import Path
from typing import Iterable

from .analysis import detect_repeated_groups, diagnose_snapshot, estimate_corpus_compute
from .ir import MathCorpusDocument
from .themes import (
    build_font_links_html,
    build_theme_registry_payload,
    resolve_corpus_theme,
)


def _load_viewer_asset(filename: str) -> str:
    """Read a static viewer asset packaged inside ``mlektic.corpus.viewer``."""
    return resources.files("mlektic.corpus.viewer").joinpath(filename).read_text(encoding="utf-8")


def _katex_tags_html(katex_dir: str | Path | None) -> str:
    """Return CDN tags (default) or inlined local KaTeX assets for 100% offline HTML."""
    if katex_dir is None:
        return (
            '  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" '
            'crossorigin="anonymous">\n'
            '  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" '
            'crossorigin="anonymous"></script>'
        )
    base = Path(katex_dir).expanduser().resolve()
    css_path = base / "katex.min.css"
    js_path = base / "katex.min.js"
    if not css_path.is_file() or not js_path.is_file():
        raise FileNotFoundError(
            f"katex_dir must contain katex.min.css and katex.min.js; checked {base}."
        )
    katex_css = css_path.read_text(encoding="utf-8")
    katex_js = js_path.read_text(encoding="utf-8").replace("</script", r"<\/script")
    return f"  <style id=\"katex-inline-css\">\n{katex_css}\n  </style>\n  <script>\n{katex_js}\n  </script>"


def render_corpus_html(
    doc: MathCorpusDocument,
    *,
    theme: str | None = None,
    katex_dir: str | Path | None = None,
) -> str:
    """Render a standalone interactive HTML web viewer for *doc*.

    Args:
        doc: The :class:`MathCorpusDocument` to embed.
        theme: Optional Mlektic skin override (defaults to ``"davinci"``).
        katex_dir: Optional directory containing local ``katex.min.css`` and
            ``katex.min.js`` to inline for completely offline viewing.
    """
    resolved_theme = resolve_corpus_theme(theme if theme is not None else doc.theme)
    theme_class = f"skin-{resolved_theme}"

    template = _load_viewer_asset("template.html")
    css = _load_viewer_asset("viewer.css")
    js = _load_viewer_asset("viewer.js")

    payload_json = doc.to_json().replace("</", r"<\/")
    themes_json = json.dumps(
        build_theme_registry_payload(),
        ensure_ascii=False,
        allow_nan=False,
    ).replace("</", r"<\/")
    analysis_payload = {
        "compute": estimate_corpus_compute(doc.graph),
        "repeated_groups": [g.to_dict() for g in detect_repeated_groups(doc.graph)],
        "health_by_snapshot": {
            snap.id: [f.to_dict() for f in diagnose_snapshot(doc.graph, snap)]
            for snap in doc.snapshots.snapshots
        },
    }
    analysis_json = json.dumps(analysis_payload, ensure_ascii=False, allow_nan=False).replace("</", r"<\/")
    fonts_html = build_font_links_html(resolved_theme) if katex_dir is None else ""
    katex_html = _katex_tags_html(katex_dir)

    return (
        template.replace("__MLECTIC_CORPUS_TITLE__", escape(doc.title))
        .replace("__MLECTIC_CORPUS_FONTS__", fonts_html)
        .replace("__MLECTIC_CORPUS_KATEX__", katex_html)
        .replace("__MLECTIC_CORPUS_THEME_CLASS__", theme_class)
        .replace("__MLECTIC_CORPUS_ACTIVE_THEME__", escape(resolved_theme))
        .replace("__MLECTIC_CORPUS_CSS__", css)
        .replace("__MLECTIC_CORPUS_THEMES_JSON__", themes_json)
        .replace("__MLECTIC_CORPUS_ANALYSIS_JSON__", analysis_json)
        .replace("__MLECTIC_CORPUS_JSON__", payload_json)
        .replace("__MLECTIC_CORPUS_JS__", js)
    )


def export_corpus_html(
    doc: MathCorpusDocument,
    path: str | Path = "mlektic_corpus_report.html",
    *,
    theme: str | None = None,
    katex_dir: str | Path | None = None,
) -> Path:
    """Write the interactive mathematical corpus HTML report to *path* and return its resolved path.

    Args:
        doc: The :class:`MathCorpusDocument` to export.
        path: Output HTML file path. Parent directories are created automatically.
        theme: Optional Mlektic skin override (for example ``"davinci"``,
            ``"blueprint"``, or ``"chalkboard"``).
        katex_dir: Optional local KaTeX asset directory for offline rendering.

    Returns:
        Resolved :class:`pathlib.Path` pointing to the written HTML file.
    """
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_corpus_html(doc, theme=theme, katex_dir=katex_dir), encoding="utf-8")
    return destination


def _escape_latex_text(text: str) -> str:
    """Escape LaTeX text-mode metacharacters without altering HTML angle brackets or slashes."""
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
    }
    return "".join(replacements.get(ch, ch) for ch in str(text))


def display_corpus_html(
    doc: MathCorpusDocument,
    *,
    theme: str | None = None,
    height: int = 760,
):
    """Return an isolated ``IPython.display.HTML`` iframe wrapper for notebooks.

    Args:
        doc: The :class:`MathCorpusDocument` to display inline.
        theme: Optional Mlektic skin override.
        height: Fixed iframe viewport height in pixels (minimum 200).

    Returns:
        ``IPython.display.HTML`` object wrapping the self-contained viewer in an
        isolated ``<iframe srcdoc="...">`` so viewer styles and IDs never leak
        into the notebook page or collide across cells.

    Raises:
        ImportError: If ``IPython`` is not installed in the active environment.
        ValueError: If *height* is not an integer of at least 200.
    """
    if isinstance(height, bool) or not isinstance(height, int) or height < 200:
        raise ValueError("height must be an integer of at least 200.")
    try:
        from IPython.display import HTML
    except ImportError as exc:
        raise ImportError("Notebook display requires IPython. Use export_corpus_html() instead.") from exc
    rendered = render_corpus_html(doc, theme=theme)
    iframe = (
        f'<iframe srcdoc="{escape(rendered, quote=True)}" '
        f'style="width: 100%; height: {int(height)}px; border: 0; display: block;" '
        'loading="lazy"></iframe>'
    )
    return HTML(iframe)


def _resolve_visible_blocks(doc: MathCorpusDocument, expanded_ids: Iterable[str] | None):
    ids = tuple(expanded_ids) if expanded_ids is not None else doc.initial_expanded_ids
    visible_blocks, _edges = doc.graph.visible_subgraph(ids)
    return visible_blocks


def export_corpus_latex(
    doc: MathCorpusDocument,
    path: str | Path | None = None,
    *,
    expanded_ids: Iterable[str] | None = None,
    snapshot_id: str | None = None,
    standalone: bool = False,
) -> str | Path:
    """Render the visible mathematical corpus to LaTeX (and optionally write to *path*).

    Args:
        doc: Source :class:`MathCorpusDocument`.
        path: Optional file path. When ``None``, returns the LaTeX source text.
        expanded_ids: Optional explicit set of expanded container IDs defining
            which granularity slice to serialize.
        snapshot_id: Optional snapshot ID or tag whose literal numeric
            substitutions are appended after block equations.
        standalone: When ``True``, emit a complete compilable ``article``
            document with ``amsmath``/``amssymb`` preamble ready for Overleaf.

    Returns:
        Rendered LaTeX string if *path* is ``None``, otherwise the resolved
        output :class:`pathlib.Path`.
    """
    visible_blocks = _resolve_visible_blocks(doc, expanded_ids)
    snap = (
        doc.snapshots.get(snapshot_id)
        if snapshot_id
        else (doc.snapshots.snapshots[-1] if doc.snapshots.snapshots else None)
    )

    lines = [
        f"% Generated by mlektic.corpus — {doc.title}",
        rf"\section*{{{_escape_latex_text(doc.title)}}}",
        r"\subsection*{Global Forward Map}",
        rf"\[ {doc.global_math.forward_tex} \]",
    ]
    if doc.global_math.objective_tex:
        lines.extend([r"\subsection*{Objective}", rf"\[ {doc.global_math.objective_tex} \]"])
    if doc.global_math.optimizer_tex:
        lines.extend([r"\subsection*{Optimizer Rule}", rf"\[ {doc.global_math.optimizer_tex} \]"])
    if doc.global_math.scheduler_tex:
        lines.extend([r"\subsection*{Learning Rate Schedule}", rf"\[ {doc.global_math.scheduler_tex} \]"])

    lines.append(r"\subsection*{Block Mathematical Definitions}")
    for blk in visible_blocks:
        lines.append(
            rf"\subsubsection*{{{_escape_latex_text(blk.qualified_name)} ({_escape_latex_text(blk.label)})}}"
        )
        if blk.math is not None:
            lines.append(rf"\[ {blk.math.domain_map} \]")
            lines.append(rf"\[ {blk.math.instantiated or blk.math.symbolic} \]")
            lines.append(rf"\[ {blk.math.backward} \]")
        if snap and blk.id in snap.blocks:
            b_snap = snap.blocks[blk.id]
            if b_snap.numeric_substitution_tex:
                lines.append(rf"\[ {b_snap.numeric_substitution_tex} \]")

    content = "\n\n".join(lines) + "\n"
    if standalone:
        content = (
            "\\documentclass[11pt]{article}\n"
            "\\usepackage[utf8]{inputenc}\n"
            "\\usepackage{amsmath,amssymb,geometry}\n"
            "\\geometry{margin=1in}\n"
            f"\\title{{{_escape_latex_text(doc.title)}}}\n"
            "\\date{}\n"
            "\\begin{document}\n"
            "\\maketitle\n\n"
            f"{content}"
            "\\end{document}\n"
        )
    if path is None:
        return content
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination


def export_corpus_markdown(
    doc: MathCorpusDocument,
    path: str | Path | None = None,
    *,
    expanded_ids: Iterable[str] | None = None,
    snapshot_id: str | None = None,
) -> str | Path:
    """Render the visible mathematical corpus to Markdown (and optionally write to *path*).

    Args:
        doc: Source :class:`MathCorpusDocument`.
        path: Optional file path. When ``None``, returns the Markdown text.
        expanded_ids: Optional explicit set of expanded container IDs defining
            which granularity slice to include.
        snapshot_id: Optional snapshot ID or tag whose literal numeric
            substitutions are appended per block.

    Returns:
        Rendered Markdown string if *path* is ``None``, otherwise the resolved
        output :class:`pathlib.Path`.
    """
    visible_blocks = _resolve_visible_blocks(doc, expanded_ids)
    snap = (
        doc.snapshots.get(snapshot_id)
        if snapshot_id
        else (doc.snapshots.snapshots[-1] if doc.snapshots.snapshots else None)
    )

    lines = [
        f"# {doc.title}",
        "",
        f"- **Backend:** `{doc.graph.provenance.backend}` ({doc.graph.provenance.kind})",
        f"- **Parameters:** {doc.global_math.total_parameters:,} total "
        f"({doc.global_math.trainable_parameters:,} trainable)",
        "",
        "## Global Mathematics",
        "",
        f"$$\n{doc.global_math.forward_tex}\n$$",
    ]
    if doc.global_math.objective_tex:
        lines.extend(["", "### Objective", "", f"$$\n{doc.global_math.objective_tex}\n$$"])
    if doc.global_math.optimizer_tex:
        lines.extend(["", "### Optimizer", "", f"$$\n{doc.global_math.optimizer_tex}\n$$"])
    if doc.global_math.scheduler_tex:
        lines.extend(["", "### Scheduler", "", f"$$\n{doc.global_math.scheduler_tex}\n$$"])

    lines.extend(["", "## Mathematical Blocks"])
    for blk in visible_blocks:
        lines.append("")
        lines.append(f"### `{blk.qualified_name}` — {blk.label}")
        if blk.math is not None:
            lines.append(f"- **Role:** `{blk.role}` | **Status:** `{blk.math.math_status}`")
            lines.append(f"- **Domain:** ${blk.math.domain_map}$")
            lines.append("")
            lines.append(f"$$\n{blk.math.instantiated or blk.math.symbolic}\n$$")
            lines.append("")
            lines.append(f"**Backward:**\n\n$$\n{blk.math.backward}\n$$")
        if snap and blk.id in snap.blocks:
            b_snap = snap.blocks[blk.id]
            if b_snap.numeric_substitution_tex:
                lines.append("")
                lines.append(f"**Snapshot `{snap.tag}` substitution:**\n\n$$\n{b_snap.numeric_substitution_tex}\n$$")

    content = "\n".join(lines) + "\n"
    if path is None:
        return content
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination


def export_corpus_json(doc: MathCorpusDocument, path: str | Path | None = None) -> str | Path:
    """Serialize *doc* to strict JSON (and optionally write to *path*).

    Args:
        doc: Source :class:`MathCorpusDocument`.
        path: Optional file path. When ``None``, returns the JSON string.

    Returns:
        Pretty-printed JSON string if *path* is ``None``, otherwise the resolved
        output :class:`pathlib.Path`.
    """
    content = doc.to_json(indent=2) + "\n"
    if path is None:
        return content
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination


__all__ = [
    "display_corpus_html",
    "export_corpus_html",
    "export_corpus_json",
    "export_corpus_latex",
    "export_corpus_markdown",
    "render_corpus_html",
]
