"""Flat, single-fill controls and cards (Wave 2A anti-"AI slop" redesign).

Controls are one solid box: their stroke equals their fill, so no contrasting
frame is drawn, while ``borderwidth`` stays as built so measured control
geometry (step control, fit-to-width) is unchanged.  Cards and legends are
flat panels, and the HTML pages carry no side accent stripes.
"""

import re
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression, SGDRegressor

from mlektic import explain_lr_prediction, visualize_logistic, visualize_lr
from mlektic.visualization.controls import button_style, figure_style_script
from mlektic.visualization.neural._style import NEURAL_COLORS, animation_button_style
from mlektic.visualization.neural.math_view import _prediction_card_shapes
from mlektic.visualization.skins import button_colors, get_skin
from mlektic.visualization.skins.definitions import SKINS, SkinPalette
from mlektic.visualization.theme import get_legend_props, get_updatemenus

ROOT = Path(__file__).resolve().parents[1]
OPAQUE_HEX = re.compile(r"^#[0-9a-f]{6}$")
THEMES = ("classic", "academic", "dusk", "blueprint", "editorial", "davinci", "chalkboard", "lumen")


@pytest.fixture(scope="module")
def linear_data():
    rng = np.random.default_rng(11)
    X = rng.uniform(-2, 3, size=(40, 1))
    y = 0.8 + 1.7 * X[:, 0] + rng.normal(0, 0.2, 40)
    return X, y


def _menus(figure):
    return list(figure.layout.updatemenus or ())


def _assert_flat_menus(figure):
    menus = _menus(figure)
    assert menus, "expected at least one update menu"
    for menu in menus:
        assert menu.bgcolor is not None
        assert menu.bordercolor == menu.bgcolor, (menu.bgcolor, menu.bordercolor)
        # Geometry is untouched: the stroke is merely invisible.
        assert menu.borderwidth in (None, 1)


# ── tokens ───────────────────────────────────────────────────────────

def test_skin_palette_declares_control_surface():
    assert "control_surface" in SkinPalette.__dataclass_fields__


@pytest.mark.parametrize("name", sorted(SKINS))
def test_every_skin_has_an_opaque_control_surface_and_hover(name):
    palette = get_skin(name).palette
    assert OPAQUE_HEX.match(palette.control_surface), palette.control_surface
    assert OPAQUE_HEX.match(palette.control_hover), palette.control_hover
    assert palette.control_hover != palette.control_surface
    assert button_colors(name) == (palette.control_surface, palette.control_text)


@pytest.mark.parametrize(
    ("name", "surface", "hover"),
    [
        ("davinci", "#dcc89b", "#cfb882"),
        ("chalkboard", "#414f45", "#516158"),
        ("lumen", "#2a2b2c", "#3d3e3e"),
        ("blueprint", "#1a5a90", "#226aa8"),
        ("aurora", "#182e43", "#214459"),
        ("dusk", "#26303a", "#323f4a"),
        ("ember", "#331309", "#501e0c"),
        ("editorial", "#e9e1d0", "#ddd2bc"),
    ],
)
def test_control_surface_values_follow_the_design_plan(name, surface, hover):
    palette = get_skin(name).palette
    assert (palette.control_surface, palette.control_hover) == (surface, hover)


def test_theme_helpers_build_frameless_menus_and_legends():
    for theme in ("classic", "academic", "compact", "accessible"):
        (menu,) = get_updatemenus(theme=theme)
        assert menu["bordercolor"] == menu["bgcolor"]
        assert menu["borderwidth"] == 1
        legend = get_legend_props(theme=theme)
        assert legend["borderwidth"] == 0
        assert legend["bordercolor"] == legend["bgcolor"]


# ── Plotly figures ───────────────────────────────────────────────────

@pytest.mark.parametrize("theme", THEMES)
def test_animation_buttons_have_no_contrasting_frame(linear_data, theme):
    X, y = linear_data
    model = SGDRegressor(max_iter=20, tol=None, random_state=0, learning_rate="constant", eta0=0.01).fit(X, y)
    figure = visualize_lr(model, X, y, steps=4, max_frames=4, theme=theme)
    _assert_flat_menus(figure)
    style = button_style(figure)
    assert style["border"] == style["background"]
    script = figure_style_script(figure)
    assert f"stroke:{style['background']}!important" in script
    assert f":hover rect{{fill:{style['hover']}!important;stroke:{style['hover']}!important}}" in script


@pytest.mark.parametrize("theme", ["dusk", "blueprint", "editorial"])
def test_skinned_buttons_use_the_opaque_surface(linear_data, theme):
    X, y = linear_data
    figure = visualize_lr(LinearRegression().fit(X, y), X, y, steps=3, theme=theme)
    surface = get_skin(theme).palette.control_surface
    assert all(menu.bgcolor == surface == menu.bordercolor for menu in _menus(figure))


@pytest.mark.parametrize("theme", ["classic", "dusk", "davinci"])
def test_skinned_legends_are_flat_panels(linear_data, theme):
    X, y = linear_data
    figure = visualize_lr(LinearRegression().fit(X, y), X, y, steps=3, theme=theme)
    layout = figure.layout.to_plotly_json()
    legends = [value for key, value in layout.items() if key.startswith("legend") and isinstance(value, dict)]
    for legend in legends:
        assert legend.get("borderwidth", 0) == 0 or legend.get("bordercolor") == legend.get("bgcolor")


@pytest.mark.parametrize("theme", ["classic", "dusk", "editorial"])
def test_prediction_stage_buttons_and_cards_are_flat(linear_data, theme):
    X, y = linear_data
    figure = explain_lr_prediction(LinearRegression().fit(X, y), X, y, x_query=X[:1], theme=theme)
    _assert_flat_menus(figure)
    rects = [shape for shape in figure.layout.shapes or () if shape.type == "rect"]
    assert rects
    assert all(float(shape.line.width or 0) == 0 for shape in rects)


def test_logistic_animation_buttons_are_flat():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 1))
    y = (X[:, 0] > 0).astype(int)
    figure = visualize_logistic(LogisticRegression().fit(X, y), X, y, steps=4, max_frames=4, theme="chalkboard")
    _assert_flat_menus(figure)


def test_neural_controls_and_cards_are_flat():
    style = animation_button_style()
    assert style["bordercolor"] == style["bgcolor"] == NEURAL_COLORS["button_bg"]
    assert style["borderwidth"] == 1
    for shape in _prediction_card_shapes(3):
        assert shape["line"]["width"] == 0
        assert shape["fillcolor"] == NEURAL_COLORS["panel"]


# ── HTML pages ───────────────────────────────────────────────────────

def _style_block(html: str) -> str:
    match = re.search(r"<style>(.*?)</style>", html, re.S)
    assert match, "page has no <style> block"
    return match.group(1)


def _rule(css: str, selector: str) -> str:
    match = re.search(r"(?:^|[}\s])" + re.escape(selector) + r"\s*\{([^}]*)\}", css)
    assert match, f"no rule for {selector!r}"
    return match.group(1)


def test_course_page_uses_flat_controls_without_side_stripes():
    html = (ROOT / "course" / "notacion_matematica.html").read_text(encoding="utf-8")
    css = _style_block(html)
    assert "border-left" not in css
    for selector in (".pill", "button", ".card", ".eq", ".pitfall", ".timeline span", ".table-wrap"):
        body = _rule(css, selector)
        assert "border:0" in body, (selector, body)
        assert "solid var(--line)" not in body
    assert "background:var(--tint-strong)" in _rule(css, "button:hover")
    assert "button:focus-visible" in css
    assert "box-shadow:var(--shadow)" not in css
    # Well-formed: balanced braces and one closing tag per opening one.
    assert css.count("{") == css.count("}")
    for tag in ("style", "script", "header", "main", "nav", "body", "html"):
        assert html.count(f"<{tag}") == html.count(f"</{tag}>"), tag


def test_neural_report_badges_are_flat():
    torch = pytest.importorskip("torch")
    from mlektic import build_nn_math_report

    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 1))
    html = build_nn_math_report(model, torch.zeros(1, 2), title="Flat report")
    css = _style_block(html)
    assert "border-left" not in css
    index = _rule(css, ".index")
    assert "border:0" in index and "background:var(--badge)" in index
    assert "solid var(--positive)" not in css
    assert ":focus-visible" in css
    assert css.count("{") == css.count("}")
