# `mlektic.corpus` — PyTorch Mathematical Corpus & Viewer Guide

`mlektic.corpus` captures any PyTorch `nn.Module` or functional algorithm into a hierarchical graph of mathematical blocks, records non-intrusive numerical snapshots across `init`, `train`, `val`, and `test`, and exports an interactive self-contained HTML/KaTeX codex viewer (plus LaTeX, Markdown, and strict JSON).

---

## Requirements & Installation

`mlektic.corpus` imports cleanly without PyTorch; PyTorch is loaded lazily only when capturing graphs or running snapshot passes.

```bash
pip install -e ".[torch]"
```

The interactive HTML viewer uses KaTeX from CDN (`katex@0.16.11`) for math typesetting.

---

## 1. Quickstart (5-Line Report)

```python
import torch
import torch.nn as nn
from mlektic.corpus import build_math_corpus, export_corpus_html

model = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 2))
x_sample = torch.randn(3, 4)
targets = torch.tensor([0, 1, 0])

doc = build_math_corpus(
    model,
    x_sample,
    targets=targets,
    loss_fn=nn.CrossEntropyLoss(),
    optimizer=torch.optim.AdamW(model.parameters(), lr=1e-2),
    depth=2,
    title="MLP Mathematical Codex",
    theme="davinci",  # Default Mlektic Da Vinci skin
)
export_corpus_html(doc, "mlp_corpus.html")
```

---

## 2. Multi-Stage Training Photographs (`MathObserver`)

Capture weights, activations, histograms, bounded tensor previews, gradients, and literal numeric substitutions at multiple stages without mutating model or optimizer state:

```python
import torch
import torch.nn as nn
from mlektic.corpus import DepthPolicy, MathObserver, SnapshotConfig

model = nn.Sequential(nn.Linear(4, 12), nn.ReLU(), nn.Linear(12, 2))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

x_train, y_train = torch.randn(16, 4), torch.randint(0, 2, (16,))
x_val, y_val = torch.randn(8, 4), torch.randint(0, 2, (8,))

observer = MathObserver(
    model,
    loss_fn=loss_fn,
    optimizer=optimizer,
    scheduler=scheduler,
    depth=DepthPolicy(default_depth=2),
    config=SnapshotConfig(max_preview_elements=64, max_matrix_dim=6),
    title="Training Codex",
)

observer.snapshot("init", stage="init", step=0, inputs=x_train, targets=y_train)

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

observer.snapshot("val_final", stage="val", step=5, inputs=x_val, targets=y_val)
observer.export_html("training_corpus.html")
```

Already using Mlektic's `TorchTrainingRecorder`? Convert its history directly:

```python
from mlektic.corpus import snapshots_from_recorder

doc = snapshots_from_recorder(model, x_val, history, depth="all")
```

---

## 3. Depth & Granularity Recipes (`DepthPolicy`)

Control how deeply blocks trace and start expanded:

- `depth=1` *(default)*: expands root modules down to depth 1.
- `depth="all"`: expands every hierarchical sub-block.
- `depth="leaves"`: expands all nested levels to primitives/leaves.
- Fine-grained overrides per path, module class, or glob:

```python
from mlektic.corpus import DepthPolicy

policy = DepthPolicy(
    default_depth=1,
    max_capture_depth=4,
    per_block={
        "blocks.0": 2,
        "CausalSelfAttention": 2,
        "blocks.*.ffn": 0,
    },
    expand_primitives=True,
)
```

---

## 4. Pure PyTorch Functions, Dynamic Flow & `math_scope`

Any functional PyTorch code or model with dynamic control flow works seamlessly (`backend="auto"` chooses `torch.fx` when safe and falls back to `TorchDispatchMode`):

```python
import torch
from mlektic.corpus import build_math_corpus, math_scope

def scaled_dot_attention(q, k, v):
    with math_scope(
        "similarity_scores",
        formula=r"S = \frac{Q K^{\mathsf{T}}}{\sqrt{d_k}}",
        backward=r"\nabla_Q S = \frac{1}{\sqrt{d_k}} K",
    ):
        scores = torch.matmul(q, k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)
    return torch.matmul(torch.softmax(scores, dim=-1), v)

q = torch.randn(2, 6, 8, requires_grad=True)
k = torch.randn(2, 6, 8, requires_grad=True)
v = torch.randn(2, 6, 8, requires_grad=True)
doc = build_math_corpus(scaled_dot_attention, (q, k, v), depth="all")
```

---

## 5. Custom Mathematical Blocks (`register_math_block`)

The registry includes **131 built-in definitions** (54 modules, 54 functional ops, 11 losses, 5 optimizers, 7 schedulers), including `HuberLoss`, `CosineEmbeddingLoss`, `TripletMarginLoss`, `OneCycleLR`, `LinearLR`, and `SequentialLR`. `BatchNorm*` and `Dropout*` record explicit `train` vs `eval` mode semantics. Add your own constructs at runtime:

```python
from mlektic.corpus import register_math_block

register_math_block(
    "RMSNormCustom",
    role="normalization",
    label="RMSNorm",
    symbolic=r"\mathbf{y} = \gamma \odot \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x})}",
    backward=r"\nabla_{\mathbf{x}}\mathcal{L} = \frac{\gamma}{\operatorname{RMS}(\mathbf{x})} P_{\perp}(\nabla_{\mathbf{y}}\mathcal{L})",
    kind="module",
    replace=True,
)
```

---

## 6. Using the Interactive HTML Viewer

The viewer opens by default in Mlektic's **Da Vinci** codex skin and lets you switch among all **8 skins** (`davinci`, `editorial`, `blueprint`, `chalkboard`, `dusk`, `aurora`, `ember`, `lumen`):

| Feature | How to Use |
| :--- | :--- |
| **Vertical Atlas Graph** | Scroll vertically through Forward flow; hold `Shift` + wheel to pan horizontally; `Ctrl`/`Cmd` + wheel (or `-`/`+`/`100%`/`Fit All`) to zoom. |
| **Expand / Collapse** | Double-click any composite node, click its `[+]`/`[−]` fold toggle, or use **Expand / Collapse** & **Focus** in the Inspector. |
| **`Forward f(x)` ↔ `Backward ∇L`** | Toggle in the HUD to reverse arrows Bottom → Top, illuminate gradient paths, inspect `|∇|` norms, and switch node equations to local Jacobian rules. |
| **`Math View` vs `Raw Ops`** | `Math View` contracts shape/indexing plumbing ops (`view`, `transpose`, `getitem`, `getattr`) into pure mathematical steps; `Raw Ops` reveals every traced op. |
| **Guided Walkthrough** | Click `‹` / `›` in `Step k/N` or press `ArrowLeft` / `ArrowRight` to tour visible blocks in topological order. |
| **Snapshot Sparklines** | Open **Snapshot State** in the Inspector and click any dot on the `Training Loss`, `Param L2`, `Activation L2`, or `Gradient L2` sparklines to switch snapshots. |
| **Compare & `Copy TeX`** | Check **Compare** in the header for A-vs-B weight/activation/gradient deltas; hover any KaTeX formula and click **Copy TeX**. |
| **Folio & Ledger Views** | Switch top-right tabs to **Mathematical Folio** (printable paper treatise) or **Tensor Ledger** (sortable diagnostic metrics table). |

---

## 7. Multi-Format Export API

```python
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
# Notebook inline display (isolated iframe):
# display_corpus_html(doc, height=760)

# Interactive console exploration & architecture diff
from mlektic.corpus import diff_corpus
print(doc.summary())
print(doc.explain("Linear"))
print(doc.diagnose())
print(doc.compute_budget())
print(diff_corpus(doc_before, doc_after).summary())
```

---

## Sphinx Integration Note

Full Sphinx documentation and API reference live in `codeasdoc/torch_corpus.rst`. To keep this branch isolated from concurrent root documentation edits, `torch_corpus` was intentionally left out of `codeasdoc/index.rst` until merging—simply add `torch_corpus` under the `toctree` in `codeasdoc/index.rst` after merge.
