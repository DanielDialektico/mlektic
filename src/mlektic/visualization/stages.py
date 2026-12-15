"""Open a staged explanation on one of its own stages.

Prediction explanations carry stage buttons (Input, Substitution, Output,
Reset), each an ``update`` or ``relayout`` that fills the cards up to that
stage. A figure that opened with the cards empty showed nothing until a
button was pressed, so explanations open on the Output stage: every card
filled and the prediction drawn. The buttons still walk the stages, and Reset
still clears the cards to start the walk again.
"""

from __future__ import annotations

from typing import Any

INITIAL_STAGE = "Output"


def _set_layout(fig: Any, path: str, value: Any) -> None:
    """Assign ``value`` at a dotted layout path (``"scene.annotations"``), replacing arrays whole."""
    *parents, leaf = path.split(".")
    target = fig.layout
    for part in parents:
        target = target[part]
    target[leaf] = value


def _restyle(fig: Any, data_update: dict) -> None:
    """Apply a restyle payload: a list value gives one entry per trace, cycling like Plotly."""
    for key, value in data_update.items():
        for index, trace in enumerate(fig.data):
            item = value[index % len(value)] if isinstance(value, (list, tuple)) and value else value
            trace[key] = item


def open_at_stage(fig: Any, label: str = INITIAL_STAGE) -> str | None:
    """Apply the button labelled ``label`` to the figure's initial state.

    The button stays marked as the active one. Returns ``label``, or ``None``
    when the figure has no such button (then nothing changes). Layout values
    are assigned whole: a stage with more annotations than the figure shows
    keeps all of them (``Figure.plotly_relayout`` would drop the extra ones).
    """
    for menu in fig.layout.updatemenus or ():
        for index, button in enumerate(menu.buttons or ()):
            if button.label != label or button.method not in {"update", "relayout", "restyle"}:
                continue
            args = list(button.args or ())
            data_update: dict = {}
            layout_update: dict = {}
            if button.method == "update":
                data_update = dict(args[0] or {}) if args else {}
                layout_update = dict(args[1] or {}) if len(args) > 1 else {}
            elif button.method == "relayout":
                layout_update = dict(args[0] or {}) if args else {}
            else:
                data_update = dict(args[0] or {}) if args else {}
            _restyle(fig, data_update)
            for path, value in layout_update.items():
                _set_layout(fig, path, value)
            menu.active = index
            return label
    return None


__all__ = ["INITIAL_STAGE", "open_at_stage"]
