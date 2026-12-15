"""Wave 2B regression tests for replay, graph composition, and local VJPs."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from mlektic.corpus.capture import capture_math_graph
from mlektic.corpus.corpus import CORPUS_REGISTRY as registry
from mlektic.corpus.ir import TensorMeta
from mlektic.corpus.snapshots import capture_snapshot, snapshots_from_recorder

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional


def spec(module):
    return registry.describe_module(module)[2]


def operation(name, **hp):
    return registry.describe_operation(name, hyperparameters=hp)[2]


def loss_spec(fn, x, y):
    inputs = tuple(TensorMeta(shape=tuple(t.shape), dtype=str(t.dtype)) for t in (x, y))
    return registry.describe_loss(fn, inputs=inputs)[2]


def test_replay_gradient_availability_and_phases():
    # B-01/15. A norm alone is useful evidence but cannot reconstruct a tensor.
    m = nn.Linear(1, 1, bias=False)
    original = m.weight.detach().clone()
    m.weight.grad = grad = torch.tensor([[100.]])
    phases = dict(parameter_phase="post_step", observation_phase="pre_step", gradient_phase="post_backward")
    history = dict(steps=[10, 20, 30, 40, 50], loss=[4.] * 5,
                   parameters={"weight": [[[1.6]]] * 5},
                   gradients={"weight": [[[4.]], [[0.]], [[0.]], [42.]]},
                   gradient_norms={"weight": [4., float("nan"), 0., 6., 7.]},
                   frame_semantics=[phases] * 5)
    frames = snapshots_from_recorder(m, torch.ones(1, 1), history).snapshots.snapshots
    assert [f.metadata["gradient_available"]["weight"] for f in frames] == [True, False, True, False, False]
    assert frames[0].blocks["root"].gradients["weight"].stats.l2_norm == 4
    assert frames[2].blocks["root"].gradients["weight"].stats.l2_norm == 0
    for i in (1, 3, 4):
        assert not frames[i].blocks["root"].gradients
    assert frames[-1].metadata["gradient_norms"] == {"weight": 7.}
    assert frames[0].metadata["frame_semantics"] == phases
    assert frames[0].metadata["activation_mode"] == "eval"
    assert frames[0].metadata["loss_source"] == "recorded"
    assert frames[0].loss == 4
    assert frames[0].blocks["root"].outputs[0].stats.mean == pytest.approx(1.6)
    assert m.weight.grad is grad
    torch.testing.assert_close(m.weight, original)


@pytest.mark.parametrize("bad", ["weight", "buffer", "shape", "unknown"])
def test_partial_replay_fails_and_restores(bad):
    m = nn.Linear(1, 1, bias=False)
    m.register_buffer("b", torch.tensor([8.]))
    m.weight.grad = grad = torch.tensor([[3.]])
    original = m.weight.detach().clone()
    params = {"weight": [[[1.]], [[2.]]]}
    buffers = {"b": [[3.], [4.]]}
    if bad == "unknown":
        params["extra"] = [1, 2]
    elif bad == "shape":
        params["weight"][1] = [1.]
    elif bad == "weight":
        params["weight"].pop()
    else:
        buffers["b"].pop()
    with pytest.raises(ValueError, match="state|Unknown"):
        snapshots_from_recorder(m, torch.ones(1, 1), dict(steps=[1, 2], parameters=params, buffers=buffers))
    assert m.weight.grad is grad and m.b.item() == 8
    torch.testing.assert_close(m.weight, original)


def test_chain_order_rectangular_jacobians():
    m = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 4))
    x = torch.randn(2, requires_grad=True)
    graph = capture_math_graph(m, x)
    rule = graph.block_map()["root"].math.backward
    assert r"J_{1}^{\mathsf{T}} J_{2}^{\mathsf{T}}" in rule
    g = torch.randn(4)
    torch.testing.assert_close(torch.autograd.grad(m(x), x, g)[0], m[0].weight.T @ m[1].weight.T @ g)


@pytest.mark.parametrize("backend", ["fx", "dispatch"])
def test_residual_repeated_and_constant_ports(backend):
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Linear(2, 2)

        def forward(self, x):
            h = self.f(x)
            return (h + h - x) * 2

    m = Residual()
    x = torch.randn(2, requires_grad=True)
    graph = capture_math_graph(m, x, backend=backend)
    root = graph.block_map()["root"].math
    assert r"\mathbf{h}_{1} + \mathbf{h}_{1}" in root.symbolic
    assert r"\mathbf{h}_{2} - \mathbf{x}" in root.symbolic
    assert r"\mathbf{h}_{3}, 2" in root.symbolic
    assert r"\sum_{(j,p)" in root.backward
    g = torch.randn(2)
    torch.testing.assert_close(torch.autograd.grad(m(x), x, g)[0], 2 * (2 * m.f.weight.T @ g - g))


@pytest.mark.parametrize("red", ["none", "sum", "mean"])
@pytest.mark.parametrize("kind", ["MSELoss", "L1Loss", "SmoothL1Loss", "BCELoss", "BCEWithLogitsLoss", "KLDivLoss"])
def test_element_reductions(kind, red):
    x = torch.linspace(.1, .9, 6, dtype=torch.double).reshape(2, 3).requires_grad_()
    t = torch.ones_like(x)
    w = torch.tensor([1., 2., 3.])
    opts = {"weight": w} if kind.startswith("BCE") else {}
    if kind == "BCEWithLogitsLoss":
        opts["pos_weight"] = torch.tensor([4.])
    fn = getattr(nn, kind)(reduction=red, **opts)
    rule = loss_spec(fn, x, t)
    assert ("numel" in rule.backward) == (red == "mean")
    assert ("g_i" in rule.backward) == (red == "none")
    assert ("w_i" in rule.backward) == kind.startswith("BCE")
    assert ("q_i" in rule.backward) == (kind == "BCEWithLogitsLoss")
    raw = {"MSELoss": 2*(x-t), "L1Loss": (x-t).sign(), "SmoothL1Loss": x-t,
           "BCELoss": -w/x, "BCEWithLogitsLoss": -4*w*(1-x.sigmoid()), "KLDivLoss": -t}[kind]
    if kind == "KLDivLoss" and red == "mean":
        with pytest.warns(UserWarning, match="mean"):
            value = fn(x, t)
    else:
        value = fn(x, t)
    g = torch.randn_like(value)
    torch.testing.assert_close(torch.autograd.grad(value, x, g)[0], raw*g/(6 if red == "mean" else 1))


@pytest.mark.parametrize("kind", ["index", "probability", "nll"])
@pytest.mark.parametrize("red", ["none", "sum", "mean"])
def test_weighted_class_reductions(kind, red):
    x = torch.randn(3, 3, dtype=torch.double, requires_grad=True)
    w = x.new_tensor([2., 4., 5.])
    t = torch.tensor([0, 2, -7])
    valid = t != -7
    target = F.one_hot(t.clamp_min(0), 3).double()
    if kind == "probability":
        t = .7 * target + .1
        target = t
        valid[:] = True
    if kind == "nll":
        fn = nn.NLLLoss(w, ignore_index=-7, reduction=red)
    else:
        fn = nn.CrossEntropyLoss(w, ignore_index=-7, label_smoothing=.3, reduction=red)
        target = .7 * target + .1
    rule = loss_spec(fn, x, t)
    assert ("w_{y_i}" in rule.backward) == (red == "mean" and kind != "probability")
    assert ("-7" in rule.symbolic) == (kind != "probability")
    assert ("epsilon=0.3" in rule.symbolic) == (kind != "nll")
    a = w * target * valid[:, None]
    grad = -a if kind == "nll" else x.softmax(1) * a.sum(1, keepdim=True) - a
    value = fn(x, t)
    g = torch.randn_like(value)
    divisor = 3 if kind == "probability" else 7
    expected = grad * g.reshape(-1, 1) / (divisor if red == "mean" else 1)
    torch.testing.assert_close(torch.autograd.grad(value, x, g)[0], expected)


def test_unreduced_snapshot_and_kl_batchmean():
    x = torch.ones(2, 3, dtype=torch.double)
    x[0, 0] += 1e-9
    doc = capture_snapshot(nn.Identity(), x, targets=torch.zeros_like(x), loss_fn=nn.MSELoss(reduction="none"))
    snap = doc.snapshots.snapshots[0]
    assert snap.loss is None and snap.metadata["loss_source"] == "reevaluated"
    assert snap.blocks["training_loss"].outputs[0].preview == x.square().tolist()
    fn = nn.KLDivLoss(reduction="batchmean", log_target=True)
    assert "size" in loss_spec(fn, x, x).backward
    torch.testing.assert_close(fn(x, x+1), (x+1).exp().sum()/2)


def test_layernorm_affine_inside_centering():
    m = nn.LayerNorm(2).double()
    with torch.no_grad():
        m.weight.copy_(torch.tensor([1., 2.]))
    x = torch.zeros(2, dtype=torch.double, requires_grad=True)
    expected = x.new_tensor([-.5, .5]) / m.eps**.5
    torch.testing.assert_close(torch.autograd.grad(m(x).sum(), x)[0], expected)
    for rule in (spec(m), operation("layer_norm")):
        assert r"q=\gamma\odot G_y" in rule.backward and r"\sqrt{\sigma^2+\varepsilon}" in rule.backward


@pytest.mark.parametrize("backend", ["fx", "dispatch"])
@pytest.mark.parametrize("track", [False, True])
def test_eval_modes_and_batch_stats(backend, track):
    m = nn.Sequential(nn.BatchNorm1d(2, track_running_stats=track), nn.Dropout(.8))
    m[1].eval()
    x = torch.randn(4, 2, requires_grad=True)
    graph = capture_math_graph(m, x, backend=backend)
    bn, drop = [b.math for b in graph.blocks if b.op == "call_module"]
    assert m.training and m[0].training and not m[1].training
    assert ("run" in bn.backward) == track
    assert ("overline" in bn.backward) != track
    assert drop.symbolic == "y=x" and drop.backward == "G_x=G_y"
    assert "overline" in spec(m[0]).backward
    assert "Bernoulli" in spec(nn.Dropout(.8)).backward
    assert spec(nn.Dropout(1)).backward == "G_x=0"
    y = m.eval()(x)
    g = torch.randn_like(x)
    if track:
        expected = g/(m[0].running_var+m[0].eps).sqrt()
    else:
        expected = (g-g.mean(0)-y*(g*y).mean(0))/(x.var(0, unbiased=False)+m[0].eps).sqrt()
    torch.testing.assert_close(torch.autograd.grad(y, x, g)[0], expected)


@pytest.mark.parametrize("approx", ["none", "tanh"])
def test_activation_vjps(approx):
    x = torch.tensor([-.7, 0., 1.], dtype=torch.double, requires_grad=True)
    g = x.new_tensor([1., 3., 2.])
    gelu = nn.GELU(approximate=approx)
    rule = spec(gelu)
    assert ("tanh" in rule.backward) == (approx == "tanh")
    assert operation("gelu", approximate=approx).backward == rule.backward
    numerical = (gelu(x+1e-6)-gelu(x-1e-6))/2e-6
    torch.testing.assert_close(torch.autograd.grad(gelu(x), x, g)[0], numerical*g)
    assert numerical[1].item() == pytest.approx(.5)
    assert "max" not in spec(nn.LeakyReLU(2.)).symbolic
    assert "e^" in spec(nn.LogSoftmax(0)).backward
    p = x.softmax(0)
    torch.testing.assert_close(torch.autograd.grad(x.log_softmax(0), x, g)[0], g-p*g.sum())
    torch.testing.assert_close(torch.autograd.grad(p, x, g)[0], p*(g-p.dot(g)))


@pytest.mark.parametrize("name", ["add", "sub", "mul", "div", "matmul"])
def test_broadcast_vjps(name):
    x = torch.randn(3, 2, 2, requires_grad=True)
    b = (torch.rand(2, 2)+1).requires_grad_()
    out = getattr(torch, name)(x, b)
    g = torch.randn_like(out)
    dx, db = {"add": (g, g), "sub": (g, -g), "mul": (g*b, g*x),
              "div": (g/b, -g*x/b.square()), "matmul": (g@b.T, x.mT@g)}[name]
    assert "sum\\_to\\_shape" in operation(name).backward
    torch.testing.assert_close(torch.autograd.grad(out, (x, b), g), (dx, db.sum(0)))


@pytest.mark.parametrize("name", ["cat", "stack"])
def test_merge_axis(name):
    x = torch.randn(2, 3, requires_grad=True)
    y = torch.randn(2, 4 if name == "cat" else 3, requires_grad=True)
    out = getattr(torch, name)((x, y), dim=1)
    g = torch.randn_like(out)
    expected = g.split([3, 4], dim=1) if name == "cat" else g.unbind(1)
    torch.testing.assert_close(torch.autograd.grad(out, (x, y), g), expected)
    rule = operation(name, dim=1)
    assert ("slice" if name == "cat" else "unstack") in rule.backward
    assert "_{1}" in rule.backward


def test_masked_scaled_attention():
    class Attention(nn.Module):
        def forward(self, q, k, v, mask):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=.3)

    q, k, v = [torch.randn(1, 2, 3, dtype=torch.double, requires_grad=True) for _ in range(3)]
    mask = q.new_tensor([[0., -torch.inf], [0., 0.]])
    graph = capture_math_graph(Attention(), (q, k, v, mask))
    rule = next(b.math for b in graph.blocks if b.role == "attention")
    assert "+M" in rule.symbolic and "+M" in rule.backward
    assert "a=0.3" in rule.backward and "rowsum" in rule.backward
    assert "Bernoulli" in operation("scaled_dot_product_attention", dropout_p=.25).backward
    out = Attention()(q, k, v, mask)
    p = (.3*(q@k.mT)+mask).softmax(-1)
    g = torch.randn_like(out)
    dp = g@v.mT
    ds = p*(dp-(dp*p).sum(-1, keepdim=True))
    assert p[0, 0, 1] == 0
    torch.testing.assert_close(torch.autograd.grad(out, (q, k, v), g), (.3*ds@k, .3*ds.mT@q, p.mT@g))


@pytest.mark.parametrize("backend", ["fx", "dispatch"])
def test_shared_calls_tied_and_unused_parameters(backend):
    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(3, 3, bias=False)
            self.b = nn.Linear(3, 3, bias=False)
            self.b.weight = self.a.weight
            self.unused = nn.Parameter(torch.ones(2), requires_grad=False)

        def forward(self, x):
            return self.b(self.a(self.a(x)))

    model = Shared()
    doc = capture_snapshot(model, torch.ones(1, 3), backend=backend)
    assert doc.global_math.total_parameters == 11
    assert doc.global_math.trainable_parameters == 9
    calls = [b for b in doc.graph.blocks if b.module_type == "Linear"]
    assert len(calls) == 3 and all(b.parameters[0].numel == 9 for b in calls)
    assert all(doc.snapshots.snapshots[0].blocks[b.id].outputs for b in calls)


def test_compound_parameter_inventory():
    m = nn.MultiheadAttention(4, 2, batch_first=True)
    x = torch.ones(1, 2, 4)
    doc = capture_snapshot(m, (x, x, x))
    assert doc.global_math.total_parameters == sum(p.numel() for p in m.parameters())
    assert "out_proj.weight" in {p["canonical_name"] for p in doc.global_math.parameter_inventory}


@pytest.mark.skipif(not shutil.which("node"), reason="Node unavailable")
def test_inline_math_dispatch():
    js = (Path(__file__).parents[1] / "src/mlektic/corpus/viewer/viewer.js").read_text(encoding="utf8")
    start = js.index("function inlineNodeMath")
    helper = js[start:js.index("\n  }", start)+4]
    labels = ["GELU", "LogSoftmax", "Softmax", "Subtract", "Concatenate", "Stack", "Other", "LayerNorm"]
    script = helper + "\nconsole.log(JSON.stringify(" + json.dumps(labels) + """.map(
      label => inlineNodeMath({label,role:"merge"},true))));"""
    result = subprocess.check_output(["node", "-e", script], encoding="utf8")
    for text, marker in zip(json.loads(result), ["xφ", "exp(y)", "p⊙", "−g", "slice", "unstack", "∂y", "γ⊙g"]):
        assert marker in text


@pytest.mark.parametrize("bias", [False, True])
def test_linear_sequence_and_functional_bias(bias):
    m = nn.Linear(4, 5, bias=bias)
    x = torch.randn(2, 3, 4)
    g = torch.randn(2, 3, 5)
    m(x).backward(g)
    torch.testing.assert_close(m.weight.grad, g.reshape(-1, 5).T @ x.reshape(-1, 4))
    if bias:
        torch.testing.assert_close(m.bias.grad, g.sum((0, 1)))
    for rule in (spec(m), operation("linear", has_bias=bias)):
        assert "reshape" in rule.backward
        assert ("G_b" in rule.backward) == bias
        assert (r"\mathbf{b}" in rule.symbolic) == bias
    conv = nn.Conv2d(4, 4, 3, groups=2, dilation=2, bias=bias)
    assert ("b_c" in spec(conv).symbolic) == bias
    assert ("b_c" in operation("conv2d", has_bias=bias).symbolic) == bias
    assert "g=2" in spec(conv).instantiated and "d=(2, 2)" in spec(conv).instantiated


@pytest.mark.parametrize("scale", [False, True])
def test_embedding_repeats_padding_and_frequency(scale):
    m = nn.Embedding(4, 2, padding_idx=0, scale_grad_by_freq=scale)
    ids = torch.tensor([0, 1, 1, 2])
    g = torch.arange(8.).reshape(4, 2)
    m(ids).backward(g)
    expected = torch.zeros_like(m.weight)
    expected[1] = (g[1]+g[2])/(2 if scale else 1)
    expected[2] = g[3]
    torch.testing.assert_close(m.weight.grad, expected)
    assert r"k\ne 0" in spec(m).backward
    assert (r"\max" in spec(m).backward) == scale


def test_statistics_and_explicit_gradient_flag():
    from mlektic.corpus.snapshots import MathObserver, SnapshotConfig, _summarize_tensor

    config = SnapshotConfig()
    ids = torch.tensor([2**55 + 1, 2**55 + 2])
    assert _summarize_tensor("ids", ids, config).preview == ids.tolist()
    bad = _summarize_tensor("bad", torch.tensor([3., torch.inf, torch.nan]), config)
    assert bad.stats.l2_norm is None and bad.stats.has_inf and bad.stats.has_nan
    m = nn.Linear(1, 1).double()
    m.weight.grad = torch.tensor([[1.000000001]], dtype=torch.double)
    observer = MathObserver(m)
    before = observer.snapshot("before", inputs=torch.ones(1, 1), capture_grads=False)
    after = observer.snapshot("after", capture_grads=True, run_forward=False)
    assert not before.blocks["root"].gradients
    assert after.blocks["root"].gradients["weight"].stats.l2_norm == 1.000000001


def test_fx_operator_snapshot_matches_live_tensor_method():
    class Arithmetic(nn.Module):
        def forward(self, x):
            return (x+x)/2

    x = torch.tensor([1., 3.])
    doc = capture_snapshot(Arithmetic(), x, backend="fx")
    for label, expected in [("Add", 2*x), ("Divide", x)]:
        b = next(b for b in doc.graph.blocks if b.label == label)
        assert doc.snapshots.snapshots[0].blocks[b.id].outputs[0].preview == expected.tolist()
    assert operation("aten.add.Tensor").backward == operation("add").backward
    assert registry._lookup_operation("custom.notadd") is None


@pytest.mark.parametrize("backend", ["fx", "dispatch"])
def test_reversed_keyword_order(backend):
    class Difference(nn.Module):
        def forward(self, x, y):
            return torch.sub(other=x, input=y)

    doc = capture_snapshot(Difference(), (torch.ones(2), torch.zeros(2)), backend=backend)
    assert r"\mathbf{x}_{2} - \mathbf{x}_{1}" in doc.global_math.forward_tex
    sub = next(b for b in doc.graph.blocks if b.label == "Subtract")
    inputs = doc.snapshots.snapshots[0].blocks[sub.id].inputs
    assert [t.stats.mean for t in inputs] == [0, 1]


def test_probability_loss_capture():
    x = torch.tensor([[0., 1.], [1., 2.]])
    targets = [[.3, .7], [.2, .8]]
    fn = nn.CrossEntropyLoss(weight=torch.tensor([2., 3.]))
    doc = capture_snapshot(nn.Identity(), x, targets=targets, loss_fn=fn)
    block = doc.graph.block_map()["training_loss"]
    assert block.math.hyperparameters["target_kind"] == "probability"
    assert block.outputs[0].shape == ()
    snap = doc.snapshots.snapshots[0]
    assert snap.loss == pytest.approx(fn(x, torch.tensor(targets)).item())
    assert len(snap.blocks["training_loss"].inputs) == 2
