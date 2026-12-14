"""PyTorch integration tests for mlektic.corpus capture, snapshots, and HTML viewer."""

from __future__ import annotations

import json
import math
import re

import pytest

from mlektic.corpus import (
    CORPUS_REGISTRY,
    DepthPolicy,
    MathObserver,
    build_math_corpus,
    capture_math_graph,
    export_corpus_html,
    math_scope,
    register_math_block,
    snapshots_from_recorder,
)
from mlektic.neural import TorchTrainingRecorder

torch = pytest.importorskip("torch")


class ResidualBlock(torch.nn.Module):
    def __init__(self, dim: int):
        """Initialize residual block."""
        super().__init__()
        self.fc1 = torch.nn.Linear(dim, dim)
        self.act = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.fc2(self.act(self.fc1(x)))


class HierarchicalNet(torch.nn.Module):
    def __init__(self):
        """Initialize hierarchical test network."""
        super().__init__()
        self.encoder = torch.nn.Sequential(
            ResidualBlock(4),
            ResidualBlock(4),
        )
        self.head = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.encoder(x))


class DynamicControlModel(torch.nn.Module):
    def __init__(self):
        """Initialize dynamic control-flow test model."""
        super().__init__()
        self.a = torch.nn.Linear(4, 4)
        self.b = torch.nn.Linear(4, 4)

    def forward(self, x):
        if x.sum() > 0:
            return torch.tanh(self.a(x))
        return torch.relu(self.b(x))


def test_hierarchical_fx_capture_and_per_block_depth():
    model = HierarchicalNet()
    x = torch.randn(2, 4)
    policy = DepthPolicy(default_depth=1, per_block={"encoder.0": 2})
    graph = capture_math_graph(model, x, depth=policy)

    assert graph.provenance.backend == "torch.fx"
    assert graph.provenance.includes_functional_ops is True
    qnames = {b.qualified_name for b in graph.blocks}
    assert {"encoder", "encoder.0", "encoder.0.fc1", "encoder.0.act", "encoder.0.fc2", "head"}.issubset(qnames)
    assert any(b.role == "merge" and b.label == "Add" for b in graph.blocks)

    expanded = policy.initial_expanded_ids(graph)
    vis_blocks, _vis_edges = graph.visible_subgraph(expanded)
    vis_qnames = {b.qualified_name for b in vis_blocks}
    # encoder.0 is expanded to show fc1/act/fc2, while encoder.1 remains collapsed!
    assert "encoder.0.fc1" in vis_qnames
    assert "encoder.1" in vis_qnames
    assert "encoder.1.fc1" not in vis_qnames


def test_cnn_and_transformer_blocks_capture_all_levels():
    cnn = torch.nn.Sequential(
        torch.nn.Conv2d(1, 3, kernel_size=3, padding=1),
        torch.nn.BatchNorm2d(3),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Flatten(),
        torch.nn.Linear(3 * 4 * 4, 2),
    )
    doc = build_math_corpus(cnn, torch.randn(1, 1, 8, 8))
    assert doc.theme == "davinci"
    conv_block = next(b for b in doc.graph.blocks if b.module_type == "Conv2d")
    assert conv_block.math is not None
    assert "Conv2d" in conv_block.math.instantiated
    assert r"\nabla" in conv_block.math.backward
    assert doc.global_math.total_parameters > 0

    mha = torch.nn.MultiheadAttention(8, 2, batch_first=True)
    q = torch.randn(2, 3, 8)
    mha_graph = capture_math_graph(mha, (q, q.clone(), q.clone()))
    mha_block = next(
        b for b in mha_graph.blocks if b.module_type == "MultiheadAttention" and b.role == "attention"
    )
    assert mha_block.role == "attention"
    assert r"\operatorname{MHA}" in mha_block.math.symbolic


def test_dynamic_control_flow_falls_back_to_dispatch():
    model = DynamicControlModel()
    x_pos = torch.ones(1, 4)
    graph = capture_math_graph(model, x_pos)

    assert graph.provenance.backend == "torch-dispatch"
    assert graph.provenance.includes_dynamic_control_flow is True
    qnames = {b.qualified_name for b in graph.blocks}
    assert "a" in qnames
    assert "b" not in qnames


def test_pure_pytorch_function_with_math_scope():
    def scaled_attention(q, k, v):
        with math_scope("Similarity Scores", formula=r"S = \frac{QK^{\mathsf{T}}}{\sqrt{d_k}}"):
            scores = (q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)
        with math_scope("Weighted Sum", formula=r"\mathbf{y} = \operatorname{softmax}(S)V"):
            weights = torch.softmax(scores, dim=-1)
            return weights @ v

    q = torch.randn(1, 3, 4)
    doc = build_math_corpus(scaled_attention, (q, q.clone(), q.clone()), depth="all")
    assert doc.graph.provenance.backend == "torch-dispatch"
    assert doc.graph.provenance.kind == "pure-function"
    scopes = [b for b in doc.graph.blocks if b.kind == "scope"]
    assert [s.name for s in scopes] == ["Similarity Scores", "Weighted Sum"]
    assert any(b.kind == "tensor_op" and b.label == "Softmax" for b in doc.graph.blocks)
    assert len(doc.snapshots.snapshots) == 1


def test_math_observer_multi_stage_snapshots_preserve_model_and_export_html(tmp_path):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 1))
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    x_train = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    y_train = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    x_val = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
    y_val = torch.tensor([[0.5]], dtype=torch.float32)

    observer = MathObserver(
        model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        depth=DepthPolicy(default_depth=1),
    )

    model.train()
    observer.snapshot("init", stage="init", step=0, inputs=x_val, targets=y_val)
    assert model.training is True

    # Run a real training step
    optimizer.zero_grad()
    pred = model(x_train)
    loss = loss_fn(pred, y_train)
    loss.backward()
    grad_before = model[0].weight.grad.detach().clone()
    optimizer.step()
    scheduler.step()

    observer.snapshot(
        "train_1",
        stage="train",
        step=1,
        inputs=x_train,
        targets=y_train,
        loss=loss,
        metrics={"mae": 0.25},
        capture_grads=True,
    )
    # Gradients and training mode must remain intact
    assert model.training is True
    assert torch.allclose(model[0].weight.grad, grad_before)

    observer.snapshot("val_1", stage="val", step=1, inputs=x_val, targets=y_val)

    doc = observer.to_document()
    assert len(doc.snapshots.snapshots) == 3
    assert doc.global_math.objective_tex is not None
    assert doc.global_math.optimizer_tex is not None
    assert doc.global_math.scheduler_tex is not None

    # Compact Linear layer should have literal numeric substitution TeX
    lin0 = next(b for b in doc.graph.blocks if b.qualified_name == "0")
    lin0_snap = doc.snapshots.get("init").blocks[lin0.id]
    assert lin0_snap.numeric_substitution_tex is not None
    assert r"\begin{bmatrix}" in lin0_snap.numeric_substitution_tex

    diff = doc.snapshots.diff("init", "train_1")
    assert diff["blocks"][lin0.id]["total_param_norm_delta"] != 0.0

    out_html = export_corpus_html(doc, tmp_path / "corpus_report.html")
    text = out_html.read_text(encoding="utf-8")
    m = re.search(r'<script id="corpus-data" type="application/json">(.*?)</script>', text, re.S)
    assert m is not None
    embedded = json.loads(m.group(1).replace(r"<\/", "</"))
    assert len(embedded["snapshots"]["snapshots"]) == 3


def test_snapshots_from_recorder_adapter():
    torch.manual_seed(1)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Tanh(), torch.nn.Linear(2, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = torch.nn.MSELoss()
    x = torch.randn(4, 2)
    y = torch.randn(4, 1)

    rec = TorchTrainingRecorder(model, optimizer=opt, loss_fn=loss_fn)
    for step in range(4):
        opt.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        rec.record(step, loss=loss, predictions=pred, targets=y)
    rec.close()

    weights_after = model[0].weight.detach().clone()
    doc = snapshots_from_recorder(model, x[:1], rec.to_history(), steps=[0, 3])
    assert len(doc.snapshots.snapshots) == 2
    assert torch.allclose(model[0].weight, weights_after)
    assert not math.isnan(doc.snapshots.snapshots[0].loss)


def test_custom_register_math_block():
    class SwishGate(torch.nn.Module):
        def forward(self, x):
            return x * torch.sigmoid(x)

    key = "SwishGate_TestBlock"
    SwishGate.__name__ = key
    register_math_block(
        key,
        role="activation",
        label="SwishGate",
        symbolic=r"\mathbf{y} = \mathbf{x}\odot\sigma(\mathbf{x})",
        instantiated=r"\mathbf{y} = \mathbf{x}\odot\sigma(1.0\cdot\mathbf{x})",
        backward=(
            r"\nabla_{\mathbf{x}}\mathcal{L} = "
            r"(\sigma(\mathbf{x}) + \mathbf{x}\sigma(\mathbf{x})(1-\sigma(\mathbf{x})))"
            r"\odot\nabla_{\mathbf{y}}\mathcal{L}"
        ),
        replace=True,
    )
    _r, _l, spec = CORPUS_REGISTRY.describe_module(SwishGate())
    assert spec.math_status == "specialized"
    assert "1.0" in spec.instantiated


def test_fx_paths_embedding_buffer_and_bias_free_linear_accuracy():
    class Sub(torch.nn.Module):
        def __init__(self):
            """Initialize sub-block."""
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return torch.relu(self.proj(x))

    class Net(torch.nn.Module):
        def __init__(self):
            """Initialize test model with buffer + embedding + nested block."""
            super().__init__()
            self.register_buffer("pos_ids", torch.arange(3, dtype=torch.long).unsqueeze(0))
            self.pos_emb = torch.nn.Embedding(3, 4)
            self.blocks = torch.nn.Sequential(Sub())

        def forward(self, x):
            return self.blocks(x + self.pos_emb(self.pos_ids))

    model = Net()
    loss_fn = torch.nn.MSELoss()
    x = torch.randn(1, 3, 4)
    y = torch.zeros(1, 3, 4)
    obs = MathObserver(model, loss_fn=loss_fn, depth="all")
    snap = obs.snapshot("step_0", inputs=x, targets=y, loss=0.42)
    graph = obs.graph

    pos_blocks = [b for b in graph.blocks if b.qualified_name == "pos_emb"]
    assert len(pos_blocks) == 1
    assert not any("blocks.blocks" in b.qualified_name for b in graph.blocks)

    proj = next(b for b in graph.blocks if b.qualified_name == "blocks.0.proj")
    assert r"+\mathbf{b}" not in proj.math.symbolic.replace(" ", "")
    assert r"\nabla_{\mathbf{b}}" not in proj.math.backward
    assert r"\mathbf{b}" not in proj.math.glossary

    sub_container = next(b for b in graph.blocks if b.qualified_name == "blocks.0")
    assert sub_container.id in snap.blocks
    assert "training_loss" in snap.blocks
    assert snap.blocks["training_loss"].outputs[0].stats.mean == pytest.approx(0.42, abs=1e-5)
