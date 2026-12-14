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
    control_bg = "#164d80" if skin.name == "blueprint" else pal.control_background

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
        "--control-bg": control_bg,
        "--control-text": pal.control_text,
        "--control-hover": pal.control_hover or surface_2,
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
