================================================
PyTorch Mathematical Corpus (``mlektic.corpus``)
================================================

``mlektic.corpus`` transforms any PyTorch ``nn.Module`` or pure PyTorch function
into a hierarchical mathematical map (**graph of blocks**), captures multi-stage
numerical **photographs** across initialization, training, validation, and testing,
and exports a standalone interactive HTML/KaTeX codex viewer alongside LaTeX,
Markdown, and strict JSON artifacts.

Core Principles
===============

1. **Block-to-Equation Graph IR**: PyTorch models and functions are traced into a
   hierarchical ``MathGraph`` of ``MathBlock`` nodes connected by typed tensor
   ``MathEdge`` arcs. Every block carries a ``MathSpec`` with four views: tensor
   domain mapping, symbolic definition, instantiated formula with concrete
   dimensions/hyperparameters, and local Jacobian/backward rule.
2. **Configurable Granularity**: :class:`~mlektic.corpus.DepthPolicy` determines
   how deep modules and functional operations are expanded initially, while the
   HTML viewer lets readers collapse or expand any composite block interactively.
3. **Truthful Capture Provenance**: ``backend="auto"`` uses ``torch.fx`` when
   symbolic tracing succeeds and automatically falls back to live
   ``TorchDispatchMode`` tracing for pure functional pipelines or models with
   data-dependent control flow. Provenance metadata records the exact backend used.
4. **Point-in-Time Photographs**: :class:`~mlektic.corpus.MathObserver` attaches
   forward hooks temporarily inside ``torch.no_grad()`` without mutating weights,
   optimizers, or autograd graphs, recording exact tensor summary statistics,
   histograms, bounded matrix previews, gradients, and literal numeric
   substitutions.
5. **PyTorch-Free Core Import**: Importing ``mlektic.corpus`` does **not** load
   ``torch`` until graph capture or live snapshot observation is invoked.

Quickstart: One-Shot Mathematical Report
========================================

.. code-block:: python

   import torch
   import torch.nn as nn
   from mlektic.corpus import build_math_corpus, export_corpus_html

   model = nn.Sequential(
       nn.Linear(4, 8),
       nn.GELU(),
       nn.Linear(8, 2),
   )
   x_sample = torch.randn(3, 4)
   y_target = torch.tensor([0, 1, 0])
   criterion = nn.CrossEntropyLoss()
   optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

   doc = build_math_corpus(
       model,
       x_sample,
       targets=y_target,
       loss_fn=criterion,
       optimizer=optimizer,
       depth=2,
       title="MLP Mathematical Codex",
       theme="davinci",
   )
   export_corpus_html(doc, "mlp_corpus.html")

Multi-Stage Photographs with ``MathObserver``
=============================================

Use :class:`~mlektic.corpus.MathObserver` across a real training loop to capture
snapshots at ``init``, intermediate ``train`` steps (including gradients), ``val``,
and ``test``, then inspect trajectory evolution and snapshot deltas in the viewer:

.. code-block:: python

   import torch
   import torch.nn as nn
   from mlektic.corpus import DepthPolicy, MathObserver, SnapshotConfig

   model = nn.Sequential(nn.Linear(4, 12), nn.ReLU(), nn.Linear(12, 2))
   loss_fn = nn.CrossEntropyLoss()
   optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
   scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

   x_train = torch.randn(16, 4)
   y_train = torch.randint(0, 2, (16,))
   x_val = torch.randn(8, 4)
   y_val = torch.randint(0, 2, (8,))

   observer = MathObserver(
       model,
       loss_fn=loss_fn,
       optimizer=optimizer,
       scheduler=scheduler,
       depth=DepthPolicy(default_depth=2),
       config=SnapshotConfig(max_preview_elements=64, max_matrix_dim=6),
       title="SGD Training Codex",
   )

   # 1. Initial photograph before optimization
   observer.snapshot("init", stage="init", step=0, inputs=x_train, targets=y_train)

   # 2. Training step photographs (with attached gradients)
   for step in range(1, 6):
       optimizer.zero_grad()
       loss = loss_fn(model(x_train), y_train)
       loss.backward()
       if step in (1, 5):
           observer.snapshot(
               f"train_step_{step}",
               stage="train",
               step=step,
               inputs=x_train,
               targets=y_train,
               loss=loss,
               capture_grads=True,
           )
       optimizer.step()
   scheduler.step()

   # 3. Final validation photograph & export
   observer.snapshot("val_final", stage="val", step=5, inputs=x_val, targets=y_val)
   observer.export_html("training_corpus.html", theme="davinci")

Snapshot Diffs & ``TorchTrainingRecorder`` Integration
------------------------------------------------------

Programmatic comparison between any two snapshots is available through
:meth:`~mlektic.corpus.SnapshotBook.diff`:

.. code-block:: python

   doc = observer.to_document()
   diff = doc.snapshots.diff("init", "train_step_5")
   print("Loss delta:", diff["loss_delta"])

If you already recorded a training history dictionary using Mlektic's
``TorchTrainingRecorder``, reconstruct a multi-snapshot document in one call:

.. code-block:: python

   from mlektic.corpus import snapshots_from_recorder

   doc = snapshots_from_recorder(
       model,
       x_sample,
       history,
       depth="all",
       title="Recorded Training Replay",
   )

Controlling Granularity with ``DepthPolicy``
============================================

``DepthPolicy`` separates how deep PyTorch structures are traced from how deep
they are initially expanded in the interactive viewer:

.. code-block:: python

   from mlektic.corpus import DepthPolicy, build_math_corpus

   policy = DepthPolicy(
       default_depth=1,                # Expand top-level architecture on open
       max_capture_depth=4,            # Trace up to 4 levels deep
       per_block={
           "blocks.0": 2,              # Expand block 0 two levels deep
           "CausalSelfAttention": 2,   # Always expand self-attention internals
           "blocks.*.ffn": 0,          # Keep all FFN blocks collapsed initially
       },
       expand_primitives=True,         # Allow leaf FX ops to appear as nodes
   )
   doc = build_math_corpus(transformer, tokens, depth=policy)

Shortcut depth arguments accepted by ``build_math_corpus`` and ``MathObserver``:

* ``depth=1`` (default): expands root containers down to depth 1.
* ``depth="all"``: expands all hierarchical sub-blocks.
* ``depth="leaves"``: expands everything down to leaf modules/operations.

Pure Functions, Dynamic Control Flow & ``math_scope``
=====================================================

``mlektic.corpus`` is not restricted to ``nn.Module`` classes. Any pure PyTorch
function, mathematical algorithm, or model with data-dependent ``if``/``while``
control flow can be traced cleanly, optionally grouped into named semantic
sub-blocks with :func:`~mlektic.corpus.math_scope`:

.. code-block:: python

   import torch
   from mlektic.corpus import build_math_corpus, math_scope

   def scaled_cosine_attention(q, k, v):
       with math_scope(
           "similarity_matrix",
           formula=r"S = \frac{Q K^{\mathsf{T}}}{\sqrt{d}}",
           backward=r"\nabla_Q S = \frac{1}{\sqrt{d}} K,\; \nabla_K S = \frac{1}{\sqrt{d}} Q",
       ):
           scores = torch.matmul(q, k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)
       weights = torch.softmax(scores, dim=-1)
       return torch.matmul(weights, v)

   q = torch.randn(2, 6, 8, requires_grad=True)
   k = torch.randn(2, 6, 8, requires_grad=True)
   v = torch.randn(2, 6, 8, requires_grad=True)

   doc = build_math_corpus(
       scaled_cosine_attention,
       (q, k, v),
       backend="auto",  # Supports "auto", "fx", or "dispatch"
       depth="all",
   )

Extending the Built-In Mathematical Corpus
==========================================

The default :data:`~mlektic.corpus.CORPUS_REGISTRY` ships **125 specialized
PyTorch definitions** (54 ``nn.Module`` types, 54 functional/tensor operations,
8 loss functions, 5 optimizers, and 4 LR schedulers). You can register custom
modules, ops, losses, optimizers, or schedulers globally with
:func:`~mlektic.corpus.register_math_block`:

.. code-block:: python

   from mlektic.corpus import register_math_block

   register_math_block(
       "SwiGLUBlock",
       role="activation",
       label="SwiGLU FFN",
       symbolic=r"\operatorname{SwiGLU}(\mathbf{x}) = (\operatorname{SiLU}(\mathbf{x}W_1) \odot \mathbf{x}W_3) W_2",
       backward=r"\nabla_{\mathbf{x}}\mathcal{L} = J_{\text{SwiGLU}}^{\mathsf{T}} \nabla_{\mathbf{y}}\mathcal{L}",
       glossary={r"W_1, W_3": "Gated projections", r"W_2": "Output projection"},
       kind="module",
       replace=True,
   )

Both ``symbolic``, ``instantiated``, and ``backward`` also accept callables
``(subject, ctx) -> str`` where ``ctx`` contains ``inputs``, ``outputs``,
``hyperparameters``, and ``call_index``.

Built-In Registry Coverage
--------------------------

* **Modules (54)**: ``Linear``, ``Bilinear``, ``Conv1d/2d/3d``,
  ``ConvTranspose1d/2d/3d``, ``ReLU``, ``LeakyReLU``, ``ELU``, ``SELU``,
  ``GELU``, ``SiLU``, ``Sigmoid``, ``Tanh``, ``Softplus``, ``Softmax``,
  ``LogSoftmax``, ``BatchNorm1d/2d/3d``, ``LayerNorm``, ``RMSNorm``,
  ``GroupNorm``, ``InstanceNorm1d/2d/3d``, ``Dropout/1d/2d/3d``,
  ``MaxPool1d/2d/3d``, ``AvgPool1d/2d/3d``, ``AdaptiveAvgPool1d/2d/3d``,
  ``Embedding``, ``Flatten``, ``Unflatten``, ``Identity``, ``RNN``, ``RNNCell``,
  ``LSTM``, ``LSTMCell``, ``GRU``, ``GRUCell``, ``MultiheadAttention``,
  ``TransformerEncoderLayer``, ``TransformerDecoderLayer``.
* **Functional / Tensor Ops (54)**: ``linear``, ``conv1d/2d/3d``, ``matmul``,
  ``bmm``, ``mm``, ``mv``, ``einsum``, ``add``, ``sub``, ``mul``, ``truediv``,
  ``neg``, ``pow``, ``exp``, ``log``, ``sqrt``, ``rsqrt``, ``abs``, ``clamp``,
  ``relu``, ``gelu``, ``silu``, ``sigmoid``, ``tanh``, ``softmax``, ``log_softmax``,
  ``scaled_dot_product_attention``, ``layer_norm``, ``batch_norm``, ``dropout``,
  ``sum``, ``mean``, ``std``, ``var``, ``norm``, ``prod``, ``max``, ``min``,
  ``cat``, ``stack``, ``chunk``, ``split``, ``flatten``, ``view``, ``reshape``,
  ``transpose``, ``permute``, ``squeeze``, ``unsqueeze``, ``t``, ``getitem``,
  ``where``.
* **Losses (8)**: ``CrossEntropyLoss``, ``MSELoss``, ``L1Loss``,
  ``SmoothL1Loss``, ``BCEWithLogitsLoss``, ``BCELoss``, ``NLLLoss``,
  ``KLDivLoss``.
* **Optimizers (5)**: ``SGD``, ``Adam``, ``AdamW``, ``RMSprop``, ``Adagrad``.
* **LR Schedulers (4)**: ``StepLR``, ``ExponentialLR``, ``CosineAnnealingLR``,
  ``ReduceLROnPlateau``.

Interactive HTML Viewer, Skins, and Exports
===========================================

Every exported HTML report is self-contained (with KaTeX loaded via CDN for LaTeX
typesetting) and integrates all **8 Mlektic design skins** (``davinci`` default,
``editorial``, ``blueprint``, ``chalkboard``, ``dusk``, ``aurora``, ``ember``,
``lumen``). Users can switch skins, snapshots, and abstraction levels live
directly inside the browser.

Viewer Views & Pedagogical Controls
-----------------------------------

* **Atlas Graph**: vertical top-to-bottom DAG with left editorial margin
  brackets for expanded containers, dog-eared composite folds, engraved
  circular activation medallions, left-spine specimen plates, and side-lane
  residual connections.
* **Forward ``f(x)`` ↔ Backward ``∇L`` Mode**: reverses flow arrows bottom-to-top
  from Loss/Outputs, switches inline equations inside nodes to local
  Jacobian/gradient rules, displays gradient norms ``|∇|``, and pins the
  active autograd rule in the Inspector.
* **Math View vs. Raw Ops**: ``Math View`` contracts pure shape/indexing plumbing
  (``getattr``, ``getitem``, ``view``, ``transpose``, etc.) while bridging data
  edges; switch to ``Raw Ops`` in one click to audit every traced tensor op.
* **Guided Lecture Walkthrough (``‹ Step k/N ›`` or ``←`` / ``→``)**: steps
  topologically through visible blocks (top-to-bottom in Forward, bottom-to-top
  in Backward) and centers the canvas smoothly on each block.
* **Frameless Monograph Inspector**: four tabs (``Overview``,
  ``Detailed & Backward``, ``Snapshot State``, ``Sub-blocks``), hover ``Copy TeX``
  buttons on every equation, histogram + bounded value matrices, A-vs-B snapshot
  comparison deltas, and clickable Tufte **Snapshot Trajectory Sparklines**
  (click any dot to switch active snapshot across the entire report).
* **Mathematical Folio & Tensor Ledger**: full continuous paper treatise view
  plus sortable table of tensor shapes, parameter counts, activation means/L2,
  gradient L2 norms, and parameter deltas with inline micro-bars.

Additional Exports & Notebook Display
-------------------------------------

.. code-block:: python

   from mlektic.corpus import (
       display_corpus_html,
       export_corpus_html,
       export_corpus_json,
       export_corpus_latex,
       export_corpus_markdown,
   )

   export_corpus_html(doc, "report.html", theme="davinci")
   export_corpus_html(doc, "offline_report.html", katex_dir="path/to/katex")
   export_corpus_latex(doc, "report.tex", standalone=True)
   export_corpus_markdown(doc, "report.md")
   export_corpus_json(doc, "report.json")
   # In Jupyter / Colab notebooks (isolated in an <iframe srcdoc="...">):
   # display_corpus_html(doc, theme="editorial", height=760)

``export_corpus_latex(..., standalone=True)`` emits a complete compilable
``article`` document ready for Overleaf. ``export_corpus_html(..., katex_dir=...)``
and ``render_corpus_html(..., katex_dir=...)`` inline local ``katex.min.css``
and ``katex.min.js`` assets for 100% offline use. The viewer export menu also
supports **Download .svg**, the HUD adds **Fold ×N** to collapse repeated
homogeneous sibling stacks (with a ``Layer 1..N`` picker in the Inspector),
and the Tensor Ledger adds **FLOPs**, **Health**, and an **Anomalies only**
filter.

Console Exploration, Architecture Diffs & Diagnostics
-----------------------------------------------------

.. code-block:: python

   from mlektic.corpus import build_math_corpus, diff_corpus

   doc_b = build_math_corpus(model, x, verify_vjp=True)
   print(doc_b.summary())
   print(doc_b.explain("Linear"))
   print(doc_b.diagnose())
   print(doc_b.repeated_groups())
   print(doc_b.compute_budget())
   print(diff_corpus(doc_a, doc_b).summary())

The registry now ships **131 built-in definitions** (adding ``HuberLoss``,
``CosineEmbeddingLoss``, ``TripletMarginLoss``, ``OneCycleLR``, ``LinearLR``,
and ``SequentialLR``, plus explicit ``train``/``eval`` mode metadata for
``BatchNorm*`` and ``Dropout*``). Numeric substitutions also cover
``LayerNorm``/``RMSNorm``/``BatchNorm*``, ``Softmax``/``LogSoftmax``,
``scaled_dot_product_attention``, and loss blocks.

``display_corpus_html`` wraps the standalone document inside an isolated
``<iframe srcdoc="...">`` so viewer styles and DOM IDs never leak into the
notebook page or collide across cells (``height`` defaults to ``760`` px,
minimum ``200``). Theme names are validated eagerly in
``build_math_corpus``, ``capture_snapshot``, ``snapshots_from_recorder``, and
``MathObserver.to_document`` via :func:`mlektic.corpus.themes.resolve_corpus_theme`,
which also accepts Mlektic layout theme aliases (``classic``, ``academic``,
``classroom``, ``compact``, and ``accessible``). ``export_corpus_latex`` escapes
LaTeX text-mode metacharacters in titles and block headers while leaving math
blocks untouched. When the KaTeX CDN cannot be reached offline, the viewer
falls back to raw LaTeX and displays a discreet offline notice banner.

API Reference
=============

Graph Capture & Scope
---------------------

.. module:: mlektic.corpus.capture

.. autofunction:: mlektic.corpus.capture.capture_math_graph

.. autofunction:: mlektic.corpus.capture.math_scope

Depth Policy & Registry
-----------------------

.. module:: mlektic.corpus.depth

.. autoclass:: mlektic.corpus.depth.DepthPolicy
   :members:

.. module:: mlektic.corpus.corpus

.. autoclass:: mlektic.corpus.corpus.MathBlockDefinition
   :members:

.. autoclass:: mlektic.corpus.corpus.MathCorpusRegistry
   :members:

.. autofunction:: mlektic.corpus.corpus.register_math_block

.. autofunction:: mlektic.corpus.corpus.build_domain_map

Composition & Layout
--------------------

.. module:: mlektic.corpus.composer

.. autofunction:: mlektic.corpus.composer.compose_block_math

.. autofunction:: mlektic.corpus.composer.build_global_math

.. module:: mlektic.corpus.layout

.. autofunction:: mlektic.corpus.layout.compute_layout

Snapshots & Multi-Stage Observation
-----------------------------------

.. module:: mlektic.corpus.snapshots

.. autoclass:: mlektic.corpus.snapshots.SnapshotConfig
   :members:

.. autoclass:: mlektic.corpus.snapshots.MathObserver
   :members:

.. autofunction:: mlektic.corpus.snapshots.build_math_corpus

.. autofunction:: mlektic.corpus.snapshots.capture_snapshot

.. autofunction:: mlektic.corpus.snapshots.snapshots_from_recorder

Intermediate Representation (IR)
--------------------------------

.. module:: mlektic.corpus.ir

.. autoclass:: mlektic.corpus.ir.MathCorpusDocument
   :members:

.. autoclass:: mlektic.corpus.ir.MathGraph
   :members:

.. autoclass:: mlektic.corpus.ir.MathBlock
   :members:

.. autoclass:: mlektic.corpus.ir.MathEdge
   :members:

.. autoclass:: mlektic.corpus.ir.MathSpec
   :members:

.. autoclass:: mlektic.corpus.ir.CaptureProvenance
   :members:

.. autoclass:: mlektic.corpus.ir.GlobalMathSummary
   :members:

.. autoclass:: mlektic.corpus.ir.SnapshotBook
   :members:

.. autoclass:: mlektic.corpus.ir.MathSnapshot
   :members:

.. autoclass:: mlektic.corpus.ir.BlockSnapshot
   :members:

.. autoclass:: mlektic.corpus.ir.TensorSnapshot
   :members:

.. autoclass:: mlektic.corpus.ir.TensorStats
   :members:

.. autoclass:: mlektic.corpus.ir.TensorMeta
   :members:

.. autoclass:: mlektic.corpus.ir.ParameterMeta
   :members:

Exporters & Design Themes
-------------------------

.. module:: mlektic.corpus.exporter

.. autofunction:: mlektic.corpus.exporter.render_corpus_html

.. autofunction:: mlektic.corpus.exporter.export_corpus_html

.. autofunction:: mlektic.corpus.exporter.display_corpus_html

.. autofunction:: mlektic.corpus.exporter.export_corpus_latex

.. autofunction:: mlektic.corpus.exporter.export_corpus_markdown

.. autofunction:: mlektic.corpus.exporter.export_corpus_json

.. module:: mlektic.corpus.themes

.. autofunction:: mlektic.corpus.themes.available_corpus_themes

.. autofunction:: mlektic.corpus.themes.resolve_corpus_theme

Analysis, Diffs & Diagnostics
-----------------------------

.. module:: mlektic.corpus.analysis

.. autoclass:: mlektic.corpus.analysis.CorpusDiff
   :members:

.. autofunction:: mlektic.corpus.analysis.diff_corpus

.. autoclass:: mlektic.corpus.analysis.RepeatedBlockGroup
   :members:

.. autofunction:: mlektic.corpus.analysis.detect_repeated_groups

.. autofunction:: mlektic.corpus.analysis.estimate_block_compute

.. autofunction:: mlektic.corpus.analysis.estimate_corpus_compute

.. autoclass:: mlektic.corpus.analysis.HealthFinding
   :members:

.. autofunction:: mlektic.corpus.analysis.diagnose_snapshot
