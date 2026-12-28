"""Mlektic skin-to-HTML theme bridge for ``mlektic.corpus`` reports."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from ..visualization.skins.definitions import SKINS, Skin

DEFAULT_CORPUS_THEME = "davinci"

_THEME_ORDER: Tuple[str, ...] = (
    "davinci",
    "editorial",
    "blueprint",
    "chalkboard",
    "dusk",
    "aurora",
    "ember",
    "lumen",
)

_ALIASES: Dict[str, str] = {
    "dark": "dusk",
    "light": "editorial",
    "da_vinci": "davinci",
    "da-vinci": "davinci",
    "classic": "dusk",
    "academic": "editorial",
    "classroom": "editorial",
    "compact": "editorial",
    "accessible": "dusk",
}

_LABELS: Dict[str, str] = {
    "davinci": "Da Vinci",
    "editorial": "Editorial",
    "blueprint": "Blueprint",
    "chalkboard": "Chalkboard",
    "dusk": "Dusk",
    "aurora": "Aurora",
    "ember": "Ember",
    "lumen": "Lumen",
}


def available_corpus_themes() -> Tuple[str, ...]:
    """Return ordered Mlektic skin names supported by ``mlektic.corpus``."""
    ordered = [name for name in _THEME_ORDER if name in SKINS]
    extras = [name for name in SKINS if name not in ordered]
    return tuple([*ordered, *extras])


def resolve_corpus_theme(theme: str | None) -> str:
    """Normalize and validate a requested skin name, defaulting to ``'davinci'``.

    Args:
        theme: Mlektic skin identifier (for example ``"davinci"``, ``"editorial"``,
            ``"blueprint"``, or ``"chalkboard"``), an alias (``"dark"``,
            ``"light"``, ``"da_vinci"``), or ``None`` for the default theme.

    Returns:
        Canonical validated theme key registered in Mlektic skins.

    Raises:
        TypeError: If *theme* is neither a ``str`` nor ``None``.
        ValueError: If *theme* does not resolve to a supported Mlektic skin.
    """
    if theme is None:
        return DEFAULT_CORPUS_THEME
    if not isinstance(theme, str):
        raise TypeError("theme must be a string or None.")
    normalized = theme.strip().lower()
    normalized = _ALIASES.get(normalized, normalized)
    if normalized not in SKINS:
        raise ValueError(
            f"Unknown theme {theme!r}. Available themes: {', '.join(available_corpus_themes())}."
        )
    return normalized


def _hex_to_rgb(color: str) -> Tuple[int, int, int]:
    cleaned = color.lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        return (24, 24, 28)
    return tuple(int(cleaned[idx : idx + 2], 16) for idx in (0, 2, 4))  # type: ignore[return-value]


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    return f"rgba({r}, {g}, {b}, {alpha:.3f})"


def _is_dark_hex(hex_color: str) -> bool:
    r, g, b = _hex_to_rgb(hex_color)
    luminance = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    return luminance < 0.5


def _is_hex(color: str) -> bool:
    cleaned = color.strip().lstrip("#")
    return color.strip().startswith("#") and len(cleaned) in (3, 6)


def _mix(fg: str, bg: str, t: float) -> str:
    """Return the opaque hex ``fg * t + bg * (1 - t)``. Both inputs must be hex."""
    (fr, fg_, fb), (br, bg_, bb) = _hex_to_rgb(fg), _hex_to_rgb(bg)
    return "#{:02x}{:02x}{:02x}".format(
        round(fr * t + br * (1 - t)),
        round(fg_ * t + bg_ * (1 - t)),
        round(fb * t + bb * (1 - t)),
    )


# Opaque, pre-mixed surface tokens per skin (design_proposal.md §6.1).
# Every control / card / node fill is a solid hex so it stays visible without a border.
# Keys: control_bg, control_hover, control_press, control_text, accent_fill,
# accent_fill_text, accent_hover, focus_ring, node_bg, node_bg_hover, node_bg_sel,
# node_terminal, node_inline, banner_bg, mathbox_bg.
_SURFACE_TOKENS: Dict[str, Dict[str, str]] = {
    "davinci": {
        "control_bg": "#dcc89b",
        "control_hover": "#cfb882",
        "control_press": "#c4ab72",
        "control_text": "#3a2a1a",
        "accent_fill": "#9a3a24",
        "accent_fill_text": "#fffaf2",
        "accent_hover": "#86311e",
        "focus_ring": "#9a3a24",
        "node_bg": "#f3e9cf",
        "node_bg_hover": "#ecdfbf",
        "node_bg_sel": "#e7d1b7",
        "node_terminal": "#e6d6ae",
        "node_inline": "#e0d2b0",
        "banner_bg": "#e1cba9",
        "mathbox_bg": "#e8ddc4",
    },
    "chalkboard": {
        "control_bg": "#43574c",
        "control_hover": "#57695e",
        "control_press": "#4d6055",
        "control_text": "#f1f1ea",
        "accent_fill": "#9fd2ee",
        "accent_fill_text": "#111827",
        "accent_hover": "#b8def3",
        "focus_ring": "#9fd2ee",
        "node_bg": "#2b4237",
        "node_bg_hover": "#34493f",
        "node_bg_sel": "#3e5954",
        "node_terminal": "#33493e",
        "node_inline": "#2c4036",
        "banner_bg": "#334b46",
        "mathbox_bg": "#374d42",
    },
    "lumen": {
        "control_bg": "#323335",
        "control_hover": "#444547",
        "control_press": "#3b3c3e",
        "control_text": "#f1f2f4",
        "accent_fill": "#f4c26b",
        "accent_fill_text": "#111827",
        "accent_hover": "#f7d08e",
        "focus_ring": "#f4c26b",
        "node_bg": "#1b1c1f",
        "node_bg_hover": "#232427",
        "node_bg_sel": "#39332a",
        "node_terminal": "#232427",
        "node_inline": "#1a1b1c",
        "banner_bg": "#2d281e",
        "mathbox_bg": "#28292c",
    },
    "blueprint": {
        "control_bg": "#1a5a90",
        "control_hover": "#226aa8",
        "control_press": "#164d80",
        "control_text": "#eaf2ff",
        "accent_fill": "#ffd166",
        "accent_fill_text": "#111827",
        "accent_hover": "#ffdb85",
        "focus_ring": "#ffd166",
        "node_bg": "#11426f",
        "node_bg_hover": "#164b7c",
        "node_bg_sel": "#37596e",
        "node_terminal": "#154a7a",
        "node_inline": "#103d6b",
        "banner_bg": "#2a4a66",
        "mathbox_bg": "#204e79",
    },
    "aurora": {
        "control_bg": "#232a52",
        "control_hover": "#2e3766",
        "control_press": "#283060",
        "control_text": "#e0f2fe",
        "accent_fill": "#fbbf24",
        "accent_fill_text": "#111827",
        "accent_hover": "#fccd52",
        "focus_ring": "#fbbf24",
        "node_bg": "#141a3f",
        "node_bg_hover": "#1b2249",
        "node_bg_sel": "#2e2f3f",
        "node_terminal": "#1b2249",
        "node_inline": "#121839",
        "banner_bg": "#262620",
        "mathbox_bg": "#1f2547",
    },
    "dusk": {
        "control_bg": "#2b3240",
        "control_hover": "#363e4f",
        "control_press": "#303847",
        "control_text": "#e3e6eb",
        "accent_fill": "#d6b673",
        "accent_fill_text": "#111827",
        "accent_hover": "#e0c58d",
        "focus_ring": "#d6b673",
        "node_bg": "#1d2330",
        "node_bg_hover": "#242b39",
        "node_bg_sel": "#373631",
        "node_terminal": "#242b39",
        "node_inline": "#1a1f2a",
        "banner_bg": "#2c2b28",
        "mathbox_bg": "#262c38",
    },
    "ember": {
        "control_bg": "#3a1a10",
        "control_hover": "#4d2416",
        "control_press": "#43200f",
        "control_text": "#ffe8d6",
        "accent_fill": "#ffe14d",
        "accent_fill_text": "#111827",
        "accent_hover": "#ffe873",
        "focus_ring": "#ffe14d",
        "node_bg": "#1a0b07",
        "node_bg_hover": "#22100a",
        "node_bg_sel": "#3b2e0d",
        "node_terminal": "#22100a",
        "node_inline": "#140806",
        "banner_bg": "#2c2507",
        "mathbox_bg": "#24140f",
    },
    "editorial": {
        "control_bg": "#e9e1d0",
        "control_hover": "#ddd2bc",
        "control_press": "#d4c7ad",
        "control_text": "#1f2328",
        # #c8553d (data accent) only reaches 4.36:1 with white; button fills use #b44a34 (5.3:1).
        "accent_fill": "#b44a34",
        "accent_fill_text": "#ffffff",
        "accent_hover": "#9e3f2b",
        "focus_ring": "#b44a34",
        "node_bg": "#fffdf8",
        "node_bg_hover": "#f6f0e4",
        "node_bg_sel": "#f7e6df",
        "node_terminal": "#efe6d3",
        "node_inline": "#efe9dc",
        "banner_bg": "#f1ddd0",
        "mathbox_bg": "#f0ebe0",
    },
}


def _surface_tokens(skin: Skin, surface: str, dark: bool, accent_text: str) -> Dict[str, str]:
    """Return opaque surface tokens for *skin*, computing a fallback for unlisted skins."""
    explicit = _SURFACE_TOKENS.get(skin.name)
    if explicit is not None:
        return dict(explicit)
    pal = skin.palette
    base = surface if _is_hex(surface) else pal.background
    text = pal.text if _is_hex(pal.text) else ("#f1f2f4" if dark else "#1f2328")
    accent = pal.accent if _is_hex(pal.accent) else text
    bg = pal.background if _is_hex(pal.background) else base
    return {
        "control_bg": _mix(text, base, 0.10 if dark else 0.12),
        "control_hover": _mix(text, base, 0.18 if dark else 0.20),
        "control_press": _mix(text, base, 0.14 if dark else 0.26),
        "control_text": pal.control_text if _is_hex(pal.control_text) else text,
        "accent_fill": accent,
        "accent_fill_text": accent_text,
        "accent_hover": _mix("#ffffff" if dark else "#000000", accent, 0.14),
        "focus_ring": accent,
        "node_bg": base,
        "node_bg_hover": _mix(text, base, 0.05),
        "node_bg_sel": _mix(accent, base, 0.14),
        "node_terminal": _mix(text, base, 0.06),
        "node_inline": _mix(text, base, 0.03),
        "banner_bg": _mix(accent, bg, 0.12),
        "mathbox_bg": _mix(text, base, 0.07),
    }


def _font_tokens(skin: Skin) -> Dict[str, str]:
    if skin.name == "davinci":
        return {
            "--font-display": "'Cormorant Garamond', Georgia, 'Times New Roman', serif",
            "--font-body": "'EB Garamond', Georgia, 'Times New Roman', serif",
            "--font-note": "Kalam, 'Segoe Print', 'Bradley Hand', cursive",
            "--font-mono": "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
        }
    if skin.name == "editorial":
        return {
            "--font-display": "Lora, Georgia, 'Times New Roman', serif",
            "--font-body": "Lora, Georgia, 'Times New Roman', serif",
            "--font-note": "Lora, Georgia, serif",
            "--font-mono": "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
        }
    if skin.name == "blueprint":
        return {
            "--font-display": "'Architects Daughter', 'Segoe Print', cursive",
            "--font-body": "Inter, 'Segoe UI', system-ui, sans-serif",
            "--font-note": "'Architects Daughter', 'Segoe Print', cursive",
            "--font-mono": "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
        }
    if skin.name == "chalkboard":
        return {
            "--font-display": "Gaegu, 'Segoe Print', cursive",
            "--font-body": "Inter, 'Segoe UI', system-ui, sans-serif",
            "--font-note": "Gaegu, 'Segoe Print', cursive",
            "--font-mono": "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
        }
    return {
        "--font-display": "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif",
        "--font-body": "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif",
        "--font-note": "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif",
        "--font-mono": "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
    }


def _skin_to_payload(skin: Skin) -> Dict[str, Any]:
    pal = skin.palette
    dark = _is_dark_hex(pal.background)
    cls = pal.classes
    c0 = cls[0] if len(cls) > 0 else pal.data
    c1 = cls[1] if len(cls) > 1 else pal.model
    c2 = cls[2] if len(cls) > 2 else pal.accent
    c3 = cls[3] if len(cls) > 3 else pal.increase
    c4 = cls[4] if len(cls) > 4 else pal.loss
    c5 = cls[5] if len(cls) > 5 else pal.decrease

    if skin.name == "davinci":
        surface = "#f3e9cf"
        surface_2 = "#e6d6ae"
        border = "rgba(58, 42, 26, 0.28)"
        border_strong = "#3a2a1a"
        ink_faint = "rgba(58, 42, 26, 0.08)"
        accent_soft = "rgba(154, 58, 36, 0.11)"
    elif skin.name == "editorial":
        surface = "#fffdf8"
        surface_2 = "#efe6d3"
        border = "rgba(31, 35, 40, 0.22)"
        border_strong = "#1f2328"
        ink_faint = "rgba(31, 35, 40, 0.06)"
        accent_soft = "rgba(200, 85, 61, 0.10)"
    else:
        surface = pal.scene_wall
        surface_2 = _rgba(pal.text, 0.07) if dark else _rgba(pal.text, 0.06)
        border = pal.axis if dark else _rgba(pal.text, 0.24)
        border_strong = pal.control_border
        ink_faint = _rgba(pal.text, 0.05)
        accent_soft = _rgba(pal.accent, 0.13)

    accent_text = "#111827" if not _is_dark_hex(pal.accent) else "#fffaf2"
    st = _surface_tokens(skin, surface, dark, accent_text)
    node_terminal_hover = _mix(st["control_text"], st["node_terminal"], 0.06)
    node_stack = _mix(st["control_text"], st["node_bg"], 0.12 if dark else 0.10)
    drawer_bg = surface if _is_hex(surface) else st["node_bg"]

    backdrop_colors = (
        list(skin.backdrop.colors)
        if skin.backdrop is not None
        else [pal.background, pal.scene_wall, pal.background]
    )
    bg_grad = (
        f"radial-gradient(circle at 48% 42%, {backdrop_colors[0]} 0%, "
        f"{backdrop_colors[min(1, len(backdrop_colors) - 1)]} 58%, "
        f"{backdrop_colors[-1]} 100%)"
    )

    css_vars: Dict[str, str] = {
        "--bg": pal.background,
        "--bg-grad": bg_grad,
        "--surface": surface,
        "--surface-2": surface_2,
        "--border": border,
        "--border-strong": border_strong,
        "--text": pal.text,
        "--muted": pal.muted,
        "--accent": pal.accent,
        "--accent-text": accent_text,
        "--accent-soft": accent_soft,
        "--positive": pal.increase,
        "--negative": pal.decrease,
        "--warning": pal.model,
        "--ink-faint": ink_faint,
        "--grid-color": pal.grid,
        "--axis-color": pal.axis,
        # Opaque control / card / node surfaces (design_proposal.md §§ 4.2, 6.1).
        "--control-bg": st["control_bg"],
        "--control-text": st["control_text"],
        "--control-hover": st["control_hover"],
        "--control-press": st["control_press"],
        "--accent-fill": st["accent_fill"],
        "--accent-fill-text": st["accent_fill_text"],
        "--accent-hover": st["accent_hover"],
        "--focus-ring": st["focus_ring"],
        "--menu-bg": st["control_bg"],
        "--node-bg": st["node_bg"],
        "--node-bg-hover": st["node_bg_hover"],
        "--node-bg-sel": st["node_bg_sel"],
        "--node-terminal": st["node_terminal"],
        "--node-terminal-hover": node_terminal_hover,
        "--node-inline": st["node_inline"],
        "--node-stack": node_stack,
        "--banner-bg": st["banner_bg"],
        "--mathbox-bg": st["mathbox_bg"],
        "--stamp-bg": st["banner_bg"],
        "--surface-card-bg": st["node_bg"],
        "--surface-control-bg": st["control_bg"],
        "--surface-control-hover": st["control_hover"],
        "--surface-node-inline": st["node_inline"],
        "--surface-drawer-bg": drawer_bg,
        "--role-input": pal.data,
        "--role-output": pal.model,
        "--role-learnable": c0 if skin.name != "davinci" else "#4a5d70",
        "--role-activation": c2,
        "--role-normalization": c4,
        "--role-regularization": c5,
        "--role-pooling": c3,
        "--role-reshape": pal.muted,
        "--role-merge": pal.accent,
        "--role-attention": c1,
        "--role-recurrent": c4,
        "--role-embedding": c0,
        "--role-reduction": pal.increase,
        "--role-loss": pal.decrease,
        "--role-optimizer": pal.increase,
        "--role-scheduler": c4,
        "--role-scope": pal.accent,
        "--role-operation": pal.muted,
        **_font_tokens(skin),
    }

    return {
        "name": skin.name,
        "label": _LABELS.get(skin.name, skin.name.title()),
        "description": skin.description,
        "is_dark": dark,
        "font_url": skin.font_url,
        "frame_css": skin.frame or "",
        "backdrop_kind": skin.backdrop.kind if skin.backdrop else "solid",
        "css_vars": css_vars,
    }


def build_theme_registry_payload() -> Dict[str, Dict[str, Any]]:
    """Return theme metadata and CSS token payloads for all Mlektic skins."""
    return {name: _skin_to_payload(SKINS[name]) for name in available_corpus_themes()}


def build_font_links_html(active_theme: str) -> str:
    """Emit Google Fonts links covering Da Vinci and sibling Mlektic skins."""
    _ = resolve_corpus_theme(active_theme)
    return (
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        '  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
        "family=Architects+Daughter&family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,500"
        "&family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400"
        "&family=Gaegu:wght@400;700&family=JetBrains+Mono:wght@400;500"
        '&family=Kalam:wght@400;700&family=Lora:wght@400;600&display=swap">'
    )


__all__ = [
    "DEFAULT_CORPUS_THEME",
    "available_corpus_themes",
    "build_font_links_html",
    "build_theme_registry_payload",
    "resolve_corpus_theme",
]
