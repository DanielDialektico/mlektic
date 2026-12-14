===================================
Animation and performance semantics
===================================

Five quantities must remain distinct:

* ``T`` — actual or estimator-reported training updates, when known;
* ``H`` — semantic checkpoints recorded or constructed (``K`` is the number of classes);
* ``N`` — checkpoints retained for display;
* ``q`` — perceptual intervals inserted between retained checkpoints;
* ``F`` — Plotly frames, which are not additional optimizer updates.

``steps`` controls H. ``max_frames`` bounds N by uniform endpoint-preserving
sampling. When ``max_frames=None``, ``frame_step`` applies a source-position
stride. Hybrid one-dimensional linear animation uses ``interpolation_frames``
or ``fps`` to improve motion between semantic checkpoints.

Playback speed
==============

``frame_duration`` is milliseconds per native frame. Larger values play more
slowly. ``transition_duration`` controls supported Plotly trace interpolation;
it does not create mathematical states or hide the model. Three-dimensional
traces retain redraw semantics.

Fluid playback
==============

Frames that change LaTeX annotations normally make Plotly redraw the whole
figure and MathJax re-typeset every equation, including the unchanged ones.
On a student laptop that can take most of a second per step, so Play falls far
behind ``frame_duration``.

Animated figures therefore carry a small browser controller
(``mlektic/visualization/assets/fluid_playback.js``). It does not change what
is drawn:

* the first time a frame is shown Plotly draws it normally, and the rendered
  equation nodes are kept;
* later visits move the traces without a full redraw and put back those exact
  nodes, so equations, positions, and fonts are pixel-identical;
* MathJax output is cached, and the equations of frames not shown yet are
  typeset one at a time while the page is idle, pausing whenever the student
  interacts, so a first visit only waits for Plotly's redraw.

The slider and Play/Pause stay Plotly's own controls. Plotly's ``execute: false``
attribute hands their commands to the controller while Plotly keeps drawing
them. Resizing, zooming, or toggling legend entries discards the kept nodes, and
they are rebuilt. Three-dimensional surfaces still rebuild their WebGL scene on
each step, but no longer re-typeset the equations.

The controller travels with the figure's HTML, so it works wherever Plotly emits
HTML: Google Colab, classic Jupyter, ``show_optimized``, and ``export_figure``.
Renderers that do not emit HTML, such as the JupyterLab and VS Code Plotly
mimetype renderers, keep Plotly's own playback; ``show_optimized(fig)`` gives
them the fluid path. Pass ``fluid_playback=False`` to ``show_optimized`` or
``export_figure`` to opt out.

Step by step
============

Every animated figure has a **Step** button beside Play/Pause. A click
stops playback and shows the next frame, so a student can read each change
before moving on; after the last frame it returns to the first. The slider
follows every step.

Every figure shows its controls in one order: Play, Pause, then **Step**.
**Step** sits under Play (a column) or after Pause (one row, when the margin
holds a single row) and always mirrors Play's label (``⏭  Step`` under
``▶  Play``, ``Step`` under ``Play``). Under Play it also takes Play's font,
height, and left edge; after Pause it is slightly smaller. Where each frame
carries many equations (multiclass models with several classes and inputs,
whose frames hold at least ``HEAVY_FRAME_TEX_CHARS`` LaTeX characters),
continuous playback is slow and hard to follow, so **Step** keeps Play's size
in every layout, inviting step-by-step reading without changing the order.

The controls share one left edge in the top margin, just above the plotting
area, and never cover an annotation: when an equation sits there they share
one row, or keep the place the figure gave Play (beside its slider, for
example). ``layout.meta["mlektic_visual"]["step_control"]`` records whether the
frames are heavy (``primary``), where the controls went, and the frame's LaTeX
size.

Plotly has no command for "the next frame", so the button uses Plotly's
``"skip"`` method and the fluid controller acts on the click. Where the
controller cannot run (``fluid_playback=False``, or a mimetype renderer such
as JupyterLab's or VS Code's Plotly renderer) the button is left out rather
than shown without effect.

Raster frames and payload size
==============================

Heat maps and contours cannot move with a redraw-free animate: their image is
only rebuilt by a replot. The controller (version 2) replots those frames with
MathJax switched off and puts the kept equation nodes back, as it already did
for WebGL traces. It also decodes base64 typed arrays inside frames, which
Plotly.js only decodes in ``fig.data``.

Builders keep animated payloads small without depending on that decoder:

* a frame lists only the traces it changes (``traces=[...]``);
* raster fields are quantized to integers in ``[0, 255]`` on one global range
  and sent as plain lists in frames, while the first state travels as a compact
  ``uint8`` typed array;
* positions that move between stages are tweened by Plotly transitions rather
  than extra frames (the representation view has one frame per stage);
* edges are grouped into a fixed number of colour/width bins, so the trace
  count does not grow with the number of edges;
* 2D model surfaces (linear plane, binary and multiclass logistic) and the
  multiclass regions send only their ``z`` values in frames, as ``float32``;
  the constant ``x``/``y`` grids and the data points stay on the base traces,
  since Plotly merges a frame into its trace. A 60-frame multiclass surface
  figure fell from about 12 MB of JSON to about 2 MB.

``export_figure`` and ``show_optimized`` also write Plotly's slash escape in its
two-character JSON form, which shortens typed-array payloads by about a third.

Several copies of Plotly.js on one page
=======================================

Notebook front ends that put every output in one page, such as VS Code and
classic Jupyter, load a copy of Plotly.js with each figure, and ``window.Plotly``
is the last one loaded. When that copy redraws a figure that another copy drew,
which 3-D, heatmap, and contour frames require, it gives the figure new event
emitters. The controller notices the change after each step and carries every
listener over: its own, so the slider and Play/Pause keep working, and Plotly's,
so the slider keeps following the animation. A slider move made while the
listeners were missing is applied afterwards.

Figure-owned controls
=====================

The dashboard starts with the complete data, model, objective, and metric
composition. Training figures preserve Play/Pause and the checkpoint slider.
Prediction explainers retain their distinct Input, Substitution, Output, and
Reset controls because those change the mathematical explanation rather than
duplicate the training timeline. They open on the Output stage, with every card
filled and the Output button marked active; the buttons still walk the stages,
and Reset clears the cards to start that walk again.

The loss panel's horizontal axis ticks states the slider labels. Plotly
labels every ``k``-th slider step, with ``k`` set by the widest label; the axis
ticks multiples of ``k`` and the final state, where both scales end, at most
nine ticks, so every other number on the axis also appears under the slider. Python estimates ``k`` from the label widths
when the figure is built, and the figure's own script re-reads the value Plotly
measured and corrects the ticks if it differs (a skin's typeface can change
it). ``layout.meta["mlektic_timeline"]`` names the axes that follow the slider.

Inspect ``MOTION-FRAME-STEP`` and ``MOTION-NATIVE-SLOW`` in
``notebooks/qa/qa_04_motion.ipynb``, and ``MOTION-CONTROL-ORDER-TICKS`` and
``MOTION-OUTPUT-STAGE-PRECISION`` for the control order, the loss-axis ticks,
and explanations that open on Output.
