"""Multi-granularity mathematical corpus registry for PyTorch modules, ops, losses, and optimizers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

from ..neural.hyperparameters import scheduler_configuration, serializable_configuration
from ..neural.semantics import NEURAL_DESCRIPTORS
from ..neural.taxonomy import module_hyperparameters, module_role
from .ir import MathSpec, TensorMeta

SpecFactory = Callable[[Any, Dict[str, Any]], str]
GlossaryFactory = Callable[[Any, Dict[str, Any]], Dict[str, str]]

_DEFAULT_BACKWARD = (
    r"\nabla_{\mathbf{x}}\mathcal{L} = "
    r"\left(\frac{\partial \mathbf{y}}{\partial \mathbf{x}}\right)^{\!\mathsf{T}}"
    r"\nabla_{\mathbf{y}}\mathcal{L}"
)


def _format_shape_domain(specs: Sequence[TensorMeta]) -> str:
    """Format tensor input or output signatures as Cartesian products of real/integer spaces."""
    if not specs:
        return r"\mathcal{X}"
    parts = []
    for spec in specs:
        if not spec.shape:
            parts.append(r"\mathbb{R}^{\ast}")
            continue
        dims = r"\times ".join(str(d) for d in spec.shape)
        field_sym = r"\mathbb{Z}" if spec.dtype and ("int" in spec.dtype or "bool" in spec.dtype) else r"\mathbb{R}"
        parts.append(rf"{field_sym}^{{{dims}}}")
    return r" \times ".join(parts)


def build_domain_map(inputs: Sequence[TensorMeta], outputs: Sequence[TensorMeta]) -> str:
    """Construct a domain-to-codomain arrow expression from tensor metadata.

    Args:
        inputs: Input tensor specifications describing shapes and dtypes.
        outputs: Output tensor specifications describing shapes and dtypes.

    Returns:
        LaTeX domain mapping expression suitable for KaTeX rendering.
    """
    return rf"{_format_shape_domain(inputs)} \longrightarrow {_format_shape_domain(outputs)}"


def _clean_hyperparams(values: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep JSON-friendly scalar/tuple hyperparameters without tensor payloads."""
    cleaned: Dict[str, Any] = {}
    for key, value in values.items():
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            cleaned[key] = f"Tensor(shape={tuple(int(d) for d in value.shape)}, dtype={value.dtype})"
        elif value is None or isinstance(value, (bool, int, float, str)):
            cleaned[key] = value
        elif isinstance(value, (tuple, list)):
            cleaned[key] = [
                item if isinstance(item, (bool, int, float, str, type(None))) else str(item)
                for item in value
            ]
        else:
            cleaned[key] = str(value)
    return cleaned


@dataclass(frozen=True)
class MathBlockDefinition:
    """Reusable multi-granularity mathematical definition for a PyTorch construct.

    Encapsulates semantic ``role``, display ``label``, symbolic template or
    factory ``symbolic``, optional specialized formula ``instantiated``,
    gradient propagation rule ``backward``, symbol ``glossary``, truthfulness
    ``math_status``, and margin ``notes``.
    """

    role: str
    label: str
    symbolic: str | SpecFactory
    instantiated: str | SpecFactory | None = None
    backward: str | SpecFactory | None = None
    glossary: Dict[str, str] | GlossaryFactory = field(default_factory=dict)
    math_status: str = "specialized"
    notes: Tuple[str, ...] = ()

    def resolve(
        self,
        subject: Any,
        *,
        inputs: Sequence[TensorMeta] = (),
        outputs: Sequence[TensorMeta] = (),
        hyperparameters: Mapping[str, Any] | None = None,
        call_index: int = 1,
    ) -> MathSpec:
        """Resolve all granularity levels for one captured block instance."""
        hp = dict(hyperparameters or {})
        ctx = {
            "inputs": tuple(inputs),
            "outputs": tuple(outputs),
            "hyperparameters": hp,
            "call_index": call_index,
        }
        symbolic_tex = self.symbolic(subject, ctx) if callable(self.symbolic) else self.symbolic
        if self.instantiated is not None:
            instantiated_tex = (
                self.instantiated(subject, ctx) if callable(self.instantiated) else self.instantiated
            )
        else:
            instantiated_tex = symbolic_tex
        if self.backward is not None:
            backward_tex = self.backward(subject, ctx) if callable(self.backward) else self.backward
        else:
            backward_tex = _DEFAULT_BACKWARD
        glossary_map = self.glossary(subject, ctx) if callable(self.glossary) else dict(self.glossary)
        return MathSpec(
            domain_map=build_domain_map(inputs, outputs),
            symbolic=symbolic_tex,
            instantiated=instantiated_tex,
            backward=backward_tex,
            glossary=glossary_map,
            hyperparameters=_clean_hyperparams(hp),
            math_status=self.math_status,
            notes=self.notes,
        )


class MathCorpusRegistry:
    """Extensible registry storing multi-level mathematical definitions."""

    def __init__(self) -> None:
        """Initialize empty registries across modules, ops, losses, optimizers, and schedulers."""
        self._modules: Dict[str, MathBlockDefinition] = {}
        self._operations: Dict[str, MathBlockDefinition] = {}
        self._losses: Dict[str, MathBlockDefinition] = {}
        self._optimizers: Dict[str, MathBlockDefinition] = {}
        self._schedulers: Dict[str, MathBlockDefinition] = {}

    @staticmethod
    def _register(
        bucket: Dict[str, MathBlockDefinition],
        key: str,
        definition: MathBlockDefinition,
        *,
        replace: bool,
        kind_label: str,
    ) -> None:
        if key in bucket and not replace:
            raise ValueError(f"A math definition is already registered for {kind_label} {key!r}.")
        bucket[key] = definition

    def register_module(
        self, module_type: str, definition: MathBlockDefinition, *, replace: bool = False
    ) -> None:
        """Register a definition for an ``nn.Module`` class name."""
        self._register(self._modules, module_type, definition, replace=replace, kind_label="module")

    def register_operation(
        self, target: str, definition: MathBlockDefinition, *, replace: bool = False
    ) -> None:
        """Register a definition for a functional or tensor operation target."""
        self._register(self._operations, target, definition, replace=replace, kind_label="operation")

    def register_loss(
        self, loss_type: str, definition: MathBlockDefinition, *, replace: bool = False
    ) -> None:
        """Register a definition for a PyTorch loss module."""
        self._register(self._losses, loss_type, definition, replace=replace, kind_label="loss")

    def register_optimizer(
        self, optimizer_type: str, definition: MathBlockDefinition, *, replace: bool = False
    ) -> None:
        """Register a definition for a PyTorch optimizer."""
        self._register(self._optimizers, optimizer_type, definition, replace=replace, kind_label="optimizer")

    def register_scheduler(
        self, scheduler_type: str, definition: MathBlockDefinition, *, replace: bool = False
    ) -> None:
        """Register a definition for a PyTorch learning-rate scheduler."""
        self._register(self._schedulers, scheduler_type, definition, replace=replace, kind_label="scheduler")

    def describe_module(
        self,
        module: Any,
        *,
        inputs: Sequence[TensorMeta] = (),
        outputs: Sequence[TensorMeta] = (),
        call_index: int = 1,
    ) -> Tuple[str, str, MathSpec]:
        """Resolve role, label, and ``MathSpec`` for a PyTorch module instance."""
        module_type = module.__class__.__name__
        hyperparams = module_hyperparameters(module)
        if not hyperparams:
            hyperparams = serializable_configuration(module)
        definition = self._modules.get(module_type)
        if definition is not None:
            return (
                definition.role,
                definition.label,
                definition.resolve(
                    module,
                    inputs=inputs,
                    outputs=outputs,
                    hyperparameters=hyperparams,
                    call_index=call_index,
                ),
            )
        neural_sem = NEURAL_DESCRIPTORS.describe_module(module, call_index)
        return (
            neural_sem.role or module_role(module_type),
            neural_sem.label,
            MathSpec(
                domain_map=build_domain_map(inputs, outputs),
                symbolic=neural_sem.formula,
                instantiated=neural_sem.formula,
                backward=_DEFAULT_BACKWARD,
                glossary={},
                hyperparameters=_clean_hyperparams(hyperparams),
                math_status=neural_sem.math_status,
            ),
        )

    def _lookup_operation(self, target: str) -> MathBlockDefinition | None:
        if target in self._operations:
            return self._operations[target]
        short = target.rsplit(".", 1)[-1]
        if short in self._operations:
            return self._operations[short]
        for key, definition in self._operations.items():
            if target.endswith(f".{key}") or target.endswith(key):
                return definition
        return None

    def describe_operation(
        self,
        target: str,
        *,
        inputs: Sequence[TensorMeta] = (),
        outputs: Sequence[TensorMeta] = (),
        hyperparameters: Mapping[str, Any] | None = None,
        call_index: int = 1,
    ) -> Tuple[str, str, MathSpec]:
        """Resolve role, label, and ``MathSpec`` for a functional or tensor operation."""
        definition = self._lookup_operation(target)
        if definition is not None:
            return (
                definition.role,
                definition.label,
                definition.resolve(
                    target,
                    inputs=inputs,
                    outputs=outputs,
                    hyperparameters=hyperparameters,
                    call_index=call_index,
                ),
            )
        neural_sem = NEURAL_DESCRIPTORS.describe_operation(target, call_index)
        return (
            neural_sem.role,
            neural_sem.label,
            MathSpec(
                domain_map=build_domain_map(inputs, outputs),
                symbolic=neural_sem.formula,
                instantiated=neural_sem.formula,
                backward=_DEFAULT_BACKWARD,
                glossary={},
                hyperparameters=_clean_hyperparams(hyperparameters or {}),
                math_status=neural_sem.math_status,
            ),
        )

    def describe_loss(
        self,
        loss_fn: Any,
        *,
        inputs: Sequence[TensorMeta] = (),
        outputs: Sequence[TensorMeta] = (),
    ) -> Tuple[str, str, MathSpec]:
        """Resolve role, label, and ``MathSpec`` for a loss module or callable."""
        loss_type = loss_fn.__class__.__name__ if hasattr(loss_fn, "__class__") else str(loss_fn)
        hyperparams = serializable_configuration(loss_fn) if hasattr(loss_fn, "__init__") else {}
        definition = self._losses.get(loss_type)
        if definition is not None:
            return (
                definition.role,
                definition.label,
                definition.resolve(loss_fn, inputs=inputs, outputs=outputs, hyperparameters=hyperparams),
            )
        return (
            "loss",
            loss_type,
            MathSpec(
                domain_map=build_domain_map(inputs, outputs),
                symbolic=r"\mathcal{L} = \ell(\hat{\mathbf{y}}, \mathbf{y})",
                instantiated=rf"\mathcal{{L}} = \mathrm{{{loss_type}}}(\hat{{\mathbf{{y}}}}, \mathbf{{y}})",
                backward=r"\mathbf{g}_{\hat{\mathbf{y}}} = \nabla_{\hat{\mathbf{y}}}\mathcal{L}",
                glossary={r"\hat{\mathbf{y}}": "Model prediction", r"\mathbf{y}": "Ground-truth target"},
                hyperparameters=_clean_hyperparams(hyperparams),
                math_status="generic",
            ),
        )

    def describe_optimizer(self, optimizer: Any) -> Tuple[str, str, MathSpec]:
        """Resolve role, label, and ``MathSpec`` for a PyTorch optimizer."""
        opt_type = optimizer.__class__.__name__
        defaults = dict(getattr(optimizer, "defaults", {}) or {})
        groups = [
            {
                k: v
                for k, v in group.items()
                if k != "params" and (v is None or isinstance(v, (bool, int, float, str, tuple, list)))
            }
            for group in getattr(optimizer, "param_groups", [])
        ]
        hyperparams = dict(defaults)
        if groups:
            hyperparams["num_param_groups"] = len(groups)
        definition = self._optimizers.get(opt_type)
        if definition is not None:
            return (
                definition.role,
                definition.label,
                definition.resolve(optimizer, hyperparameters=hyperparams),
            )
        return (
            "optimizer",
            opt_type,
            MathSpec(
                domain_map=r"\Theta_t \times \nabla_\Theta \mathcal{L} \longrightarrow \Theta_{t+1}",
                symbolic=r"\Theta_{t+1} = \mathcal{U}(\Theta_t, \nabla_\Theta\mathcal{L}, \eta_t)",
                instantiated=rf"\Theta_{{t+1}} = \mathrm{{{opt_type}}}(\Theta_t, \mathbf{{g}}_t)",
                backward=r"\text{Consumes } \mathbf{g}_t = \nabla_\Theta \mathcal{L}(\Theta_t)",
                glossary={r"\Theta_t": "Parameters at step t", r"\eta_t": "Learning rate"},
                hyperparameters=_clean_hyperparams(hyperparams),
                math_status="generic",
            ),
        )

    def describe_scheduler(self, scheduler: Any) -> Tuple[str, str, MathSpec]:
        """Resolve role, label, and ``MathSpec`` for a PyTorch LR scheduler."""
        sched_type = scheduler.__class__.__name__
        hyperparams = scheduler_configuration(scheduler)
        definition = self._schedulers.get(sched_type)
        if definition is not None:
            return (
                definition.role,
                definition.label,
                definition.resolve(scheduler, hyperparameters=hyperparams),
            )
        return (
            "scheduler",
            sched_type,
            MathSpec(
                domain_map=r"\eta_t \times t \longrightarrow \eta_{t+1}",
                symbolic=r"\eta_{t+1} = \mathcal{S}(\eta_t, t)",
                instantiated=rf"\eta_{{t+1}} = \mathrm{{{sched_type}}}(\eta_t, t)",
                backward=r"\text{Modulates optimizer step size } \eta_t",
                glossary={r"\eta_t": "Learning rate at step/epoch t"},
                hyperparameters=_clean_hyperparams(hyperparams),
                math_status="generic",
            ),
        )


def _linear_symbolic(module: Any, _ctx: Dict[str, Any]) -> str:
    if getattr(module, "bias", None) is not None:
        return r"\mathbf{y} = \mathbf{x}W^{\mathsf{T}} + \mathbf{b}"
    return r"\mathbf{y} = \mathbf{x}W^{\mathsf{T}}"


def _linear_backward(module: Any, _ctx: Dict[str, Any]) -> str:
    has_bias = getattr(module, "bias", None) is not None
    base = (
        r"\nabla_{\mathbf{x}}\mathcal{L} = (\nabla_{\mathbf{y}}\mathcal{L}) W,\quad "
        r"\nabla_W\mathcal{L} = (\nabla_{\mathbf{y}}\mathcal{L})^{\mathsf{T}}\mathbf{x}"
    )
    if has_bias:
        return base + r",\quad \nabla_{\mathbf{b}}\mathcal{L} = \sum_b \nabla_{\mathbf{y}_b}\mathcal{L}"
    return base


def _linear_glossary(module: Any, _ctx: Dict[str, Any]) -> Dict[str, str]:
    glossary = {
        r"\mathbf{x}": "Input activation vector/batch",
        r"W": "Learnable weight matrix",
    }
    if getattr(module, "bias", None) is not None:
        glossary[r"\mathbf{b}"] = "Learnable bias vector"
    return glossary


def _linear_instantiated(module: Any, _ctx: Dict[str, Any]) -> str:
    in_f = getattr(module, "in_features", "d_{in}")
    out_f = getattr(module, "out_features", "d_{out}")
    has_bias = getattr(module, "bias", None) is not None
    bias_term = (
        rf" + \mathbf{{b}},\;\mathbf{{b}}\in\mathbb{{R}}^{{{out_f}}}"
        if has_bias
        else r"\;\text{(no bias)}"
    )
    return (
        rf"\mathbf{{y}} = \mathbf{{x}}W^{{\mathsf{{T}}}}{bias_term},"
        rf"\quad W\in\mathbb{{R}}^{{{out_f}\times {in_f}}}"
    )


def _conv_instantiated(dims: int) -> SpecFactory:
    def _factory(module: Any, _ctx: Dict[str, Any]) -> str:
        c_in = getattr(module, "in_channels", "C_{in}")
        c_out = getattr(module, "out_channels", "C_{out}")
        k = getattr(module, "kernel_size", "K")
        s = getattr(module, "stride", 1)
        p = getattr(module, "padding", 0)
        has_bias = getattr(module, "bias", None) is not None
        bias_tex = r" + b_c" if has_bias else ""
        return (
            rf"\mathbf{{y}}_c = \sum_{{j=1}}^{{{c_in}}} (\mathbf{{x}}_j \star W_{{c,j}}){bias_tex},"
            rf"\quad \mathrm{{Conv{dims}d}}(C_{{\mathrm{{in}}}}={c_in},\,C_{{\mathrm{{out}}}}={c_out},\,"
            rf"k={k},\,s={s},\,p={p})"
        )

    return _factory


def _leaky_relu_instantiated(module: Any, _ctx: Dict[str, Any]) -> str:
    slope = getattr(module, "negative_slope", 0.01)
    return (
        rf"y_i = \max(x_i, {slope}\,x_i) = "
        rf"\begin{{cases}} x_i & x_i \ge 0 \\ {slope}\,x_i & x_i < 0 \end{{cases}}"
    )


def _dropout_instantiated(module: Any, _ctx: Dict[str, Any]) -> str:
    p = getattr(module, "p", 0.5)
    keep = round(1.0 - float(p), 6)
    return (
        rf"\mathbf{{y}} = \frac{{\mathbf{{m}} \odot \mathbf{{x}}}}{{{keep}}},"
        rf"\quad m_i \sim \operatorname{{Bernoulli}}({keep})\;\text{{(train)}},"
        r"\quad \mathbf{y}=\mathbf{x}\;\text{(eval)}"
    )


def _norm_instantiated(kind: str) -> SpecFactory:
    def _factory(module: Any, _ctx: Dict[str, Any]) -> str:
        eps = getattr(module, "eps", 1e-5)
        if kind == "LayerNorm":
            shape = getattr(module, "normalized_shape", ())
            return (
                r"\mathbf{y} = \boldsymbol{\gamma} \odot "
                rf"\frac{{\mathbf{{x}} - \mu}}{{\sqrt{{\sigma^2 + {eps}}}}} + \boldsymbol{{\beta}},"
                rf"\quad \mathrm{{normalized\_shape}}={shape}"
            )
        if kind == "RMSNorm":
            shape = getattr(module, "normalized_shape", ())
            return (
                r"\mathbf{y} = \boldsymbol{\gamma} \odot "
                rf"\frac{{\mathbf{{x}}}}{{\sqrt{{\frac{{1}}{{d}}\sum_i x_i^2 + {eps}}}}},"
                rf"\quad \mathrm{{normalized\_shape}}={shape}"
            )
        if kind == "GroupNorm":
            groups = getattr(module, "num_groups", "G")
            channels = getattr(module, "num_channels", "C")
            return (
                rf"y_i = \gamma_c \frac{{x_i - \mu_{{g(c)}}}}{{\sqrt{{\sigma_{{g(c)}}^2 + {eps}}}}} "
                rf"+ \beta_c,\quad G={groups},\,C={channels}"
            )
        features = getattr(module, "num_features", "C")
        return (
            rf"y_c = \gamma_c \frac{{x_c - \mu_c}}{{\sqrt{{\sigma_c^2 + {eps}}}}} + \beta_c,"
            rf"\quad C={features}"
        )

    return _factory


def _softmax_instantiated(log_mode: bool = False) -> SpecFactory:
    def _factory(module: Any, _ctx: Dict[str, Any]) -> str:
        dim = getattr(module, "dim", -1)
        if log_mode:
            return rf"y_i = x_i - \log\!\left(\sum_j e^{{x_j}}\right)\;\text{{along }}\mathrm{{dim}}={dim}"
        return rf"y_i = \frac{{e^{{x_i}}}}{{\sum_j e^{{x_j}}}}\;\text{{along }}\mathrm{{dim}}={dim}"

    return _factory


def _mha_instantiated(module: Any, _ctx: Dict[str, Any]) -> str:
    d_model = getattr(module, "embed_dim", "d")
    heads = getattr(module, "num_heads", "h")
    d_k = (
        int(d_model) // int(heads)
        if isinstance(d_model, int) and isinstance(heads, int) and heads
        else "d_k"
    )
    return (
        rf"\operatorname{{MHA}}(Q,K,V)=\operatorname{{Concat}}(\mathrm{{head}}_1,\ldots,"
        rf"\mathrm{{head}}_{{{heads}}})W^O,\quad \mathrm{{head}}_i = "
        rf"\operatorname{{softmax}}\!\left(\frac{{Q W_i^Q (K W_i^K)^{{\mathsf{{T}}}}}}{{\sqrt{{{d_k}}}}}\right)"
        r" V W_i^V"
    )


def _reduction_tex(name: str) -> str:
    if name == "sum":
        return r"\mathcal{L} = \sum_{n=1}^{N} \ell_n"
    if name == "none":
        return r"\mathcal{L} = (\ell_1,\ldots,\ell_N)"
    return r"\mathcal{L} = \frac{1}{N}\sum_{n=1}^{N}\ell_n"


def _loss_instantiated(core_expr: str) -> SpecFactory:
    def _factory(loss_fn: Any, _ctx: Dict[str, Any]) -> str:
        red = getattr(loss_fn, "reduction", "mean")
        return rf"{_reduction_tex(str(red))},\quad \ell_n = {core_expr}"

    return _factory


def _sgd_instantiated(opt: Any, ctx: Dict[str, Any]) -> str:
    hp = ctx["hyperparameters"]
    lr = hp.get("lr", r"\eta")
    mom = hp.get("momentum", 0)
    wd = hp.get("weight_decay", 0)
    if mom:
        return (
            rf"\mathbf{{g}}_t \leftarrow \nabla_\Theta \mathcal{{L}} + {wd}\,\Theta_t,\quad "
            rf"\mathbf{{v}}_{{t+1}} = {mom}\,\mathbf{{v}}_t + \mathbf{{g}}_t,\quad "
            rf"\Theta_{{t+1}} = \Theta_t - {lr}\,\mathbf{{v}}_{{t+1}}"
        )
    return rf"\Theta_{{t+1}} = \Theta_t - {lr}\,\left(\nabla_\Theta \mathcal{{L}} + {wd}\,\Theta_t\right)"


def _adam_instantiated(decoupled: bool = False) -> SpecFactory:
    def _factory(_opt: Any, ctx: Dict[str, Any]) -> str:
        hp = ctx["hyperparameters"]
        lr = hp.get("lr", 1e-3)
        betas = hp.get("betas", (0.9, 0.999))
        b1, b2 = betas[0], betas[1]
        eps = hp.get("eps", 1e-8)
        wd = hp.get("weight_decay", 0)
        decay_term = rf" - {lr}\cdot {wd}\,\Theta_t" if decoupled and wd else ""
        return (
            rf"\mathbf{{m}}_t = {b1}\mathbf{{m}}_{{t-1}} + (1-{b1})\mathbf{{g}}_t,\quad "
            rf"\mathbf{{v}}_t = {b2}\mathbf{{v}}_{{t-1}} + (1-{b2})\mathbf{{g}}_t^2,\quad "
            rf"\Theta_{{t+1}} = \Theta_t{decay_term} - {lr}\,"
            rf"\frac{{\hat{{\mathbf{{m}}}}_t}}{{\sqrt{{\hat{{\mathbf{{v}}}}_t}} + {eps}}}"
        )

    return _factory


def _register_core_modules(reg: MathCorpusRegistry) -> None:
    reg.register_module(
        "Linear",
        MathBlockDefinition(
            role="learnable",
            label="Linear",
            symbolic=_linear_symbolic,
            instantiated=_linear_instantiated,
            backward=_linear_backward,
            glossary=_linear_glossary,
        ),
    )
    reg.register_module(
        "Bilinear",
        MathBlockDefinition(
            role="learnable",
            label="Bilinear",
            symbolic=r"y_k = \mathbf{x}_1^{\mathsf{T}} W_k \mathbf{x}_2 + b_k",
            backward=(
                r"\nabla_{\mathbf{x}_1}\mathcal{L} = \sum_k (\nabla_{y_k}\mathcal{L}) W_k \mathbf{x}_2,\quad "
                r"\nabla_{\mathbf{x}_2}\mathcal{L} = \sum_k (\nabla_{y_k}\mathcal{L}) W_k^{\mathsf{T}} \mathbf{x}_1"
            ),
            glossary={r"W_k": "Bilinear interaction tensor slice k"},
        ),
    )
    for dims in (1, 2, 3):
        reg.register_module(
            f"Conv{dims}d",
            MathBlockDefinition(
                role="learnable",
                label=f"Conv{dims}d",
                symbolic=r"\mathbf{y}_c = \sum_j (\mathbf{x}_j \star W_{c,j}) + b_c",
                instantiated=_conv_instantiated(dims),
                backward=(
                    r"\nabla_{\mathbf{x}}\mathcal{L} = \nabla_{\mathbf{y}}\mathcal{L} \star^{\mathsf{T}} W,\quad "
                    r"\nabla_W\mathcal{L} = \mathbf{x} \star \nabla_{\mathbf{y}}\mathcal{L}"
                ),
                glossary={r"\star": "Valid cross-correlation operator", r"W_{c,j}": "Convolution kernel"},
            ),
        )
        reg.register_module(
            f"ConvTranspose{dims}d",
            MathBlockDefinition(
                role="learnable",
                label=f"ConvTranspose{dims}d",
                symbolic=r"\mathbf{y}_c = \sum_j (\mathbf{x}_j \star^{\mathsf{T}} W_{j,c}) + b_c",
                backward=r"\nabla_{\mathbf{x}}\mathcal{L} = \nabla_{\mathbf{y}}\mathcal{L} \star W",
                glossary={r"\star^{\mathsf{T}}": "Transposed convolution operator"},
            ),
        )

    for norm_name in ("BatchNorm1d", "BatchNorm2d", "BatchNorm3d"):
        reg.register_module(
            norm_name,
            MathBlockDefinition(
                role="normalization",
                label=norm_name,
                symbolic=r"y_c = \gamma_c \frac{x_c - \mu_c}{\sqrt{\sigma_c^2 + \varepsilon}} + \beta_c",
                instantiated=_norm_instantiated(norm_name),
                backward=(
                    r"\nabla_{x_i}\mathcal{L} = \frac{\gamma_c}{\sqrt{\sigma_c^2+\varepsilon}}"
                    r"\left(\nabla_{y_i}\mathcal{L} - \overline{\nabla_{y}\mathcal{L}} - "
                    r"\hat{x}_i\,\overline{\nabla_{y}\mathcal{L}\cdot\hat{x}}\right)"
                ),
                glossary={r"\mu_c,\sigma_c^2": "Channel mean and variance", r"\gamma_c,\beta_c": "Affine scale/shift"},
            ),
        )
    for norm_name in ("InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d"):
        reg.register_module(
            norm_name,
            MathBlockDefinition(
                role="normalization",
                label=norm_name,
                symbolic=(
                    r"y_{n,c} = \gamma_c \frac{x_{n,c} - \mu_{n,c}}{\sqrt{\sigma_{n,c}^2 + \varepsilon}} + \beta_c"
                ),
                instantiated=_norm_instantiated(norm_name),
                backward=r"\nabla_{x_{n,c}}\mathcal{L}\text{ normalized independently per sample and channel}",
            ),
        )
    reg.register_module(
        "LayerNorm",
        MathBlockDefinition(
            role="normalization",
            label="LayerNorm",
            symbolic=(
                r"\mathbf{y} = \boldsymbol{\gamma} \odot "
                r"\frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \boldsymbol{\beta}"
            ),
            instantiated=_norm_instantiated("LayerNorm"),
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = \frac{1}{\sigma}\left(\mathbf{g} - \bar{\mathbf{g}} - "
                r"\hat{\mathbf{x}}\langle\mathbf{g},\hat{\mathbf{x}}\rangle/d\right),\quad "
                r"\mathbf{g}=\boldsymbol{\gamma}\odot\nabla_{\mathbf{y}}\mathcal{L}"
            ),
            glossary={
                r"\mu,\sigma^2": "Mean and variance over normalized dims",
                r"\boldsymbol{\gamma},\boldsymbol{\beta}": "Learnable affine parameters",
            },
        ),
    )
    reg.register_module(
        "GroupNorm",
        MathBlockDefinition(
            role="normalization",
            label="GroupNorm",
            symbolic=r"y_i = \gamma_c \frac{x_i - \mu_{g(c)}}{\sqrt{\sigma_{g(c)}^2 + \varepsilon}} + \beta_c",
            instantiated=_norm_instantiated("GroupNorm"),
            backward=r"\text{Gradient normalized within each channel group } g(c)",
        ),
    )
    reg.register_module(
        "RMSNorm",
        MathBlockDefinition(
            role="normalization",
            label="RMSNorm",
            symbolic=(
                r"\mathbf{y} = \boldsymbol{\gamma} \odot \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x})},"
                r"\quad \operatorname{RMS}(\mathbf{x})=\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}"
            ),
            instantiated=_norm_instantiated("RMSNorm"),
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = \frac{\mathbf{g}}{\operatorname{RMS}(\mathbf{x})} - "
                r"\frac{\mathbf{x}\langle\mathbf{g},\mathbf{x}\rangle}{d\,\operatorname{RMS}(\mathbf{x})^3}"
            ),
        ),
    )


def _register_activations_and_structure(reg: MathCorpusRegistry) -> None:
    reg.register_module(
        "ReLU",
        MathBlockDefinition(
            role="activation",
            label="ReLU",
            symbolic=r"\mathbf{y} = \max(0, \mathbf{x})",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\mathbf{1}_{\{\mathbf{x} > 0\}} \odot \nabla_{\mathbf{y}}\mathcal{L}"
            ),
            glossary={r"\mathbf{1}_{\{\mathbf{x}>0\}}": "Elementwise active-unit indicator"},
        ),
    )
    reg.register_module(
        "LeakyReLU",
        MathBlockDefinition(
            role="activation",
            label="LeakyReLU",
            symbolic=r"y_i = \max(x_i, \alpha x_i)",
            instantiated=_leaky_relu_instantiated,
            backward=r"\frac{\partial y_i}{\partial x_i} = \begin{cases} 1 & x_i \ge 0 \\ \alpha & x_i < 0 \end{cases}",
            glossary={r"\alpha": "Negative slope hyperparameter"},
        ),
    )
    reg.register_module(
        "Sigmoid",
        MathBlockDefinition(
            role="activation",
            label="Sigmoid",
            symbolic=r"\mathbf{y} = \sigma(\mathbf{x}) = \frac{1}{1 + e^{-\mathbf{x}}}",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\mathbf{y} \odot (1 - \mathbf{y}) \odot \nabla_{\mathbf{y}}\mathcal{L}"
            ),
        ),
    )
    reg.register_module(
        "Tanh",
        MathBlockDefinition(
            role="activation",
            label="Tanh",
            symbolic=(
                r"\mathbf{y} = \tanh(\mathbf{x}) = "
                r"\frac{e^{\mathbf{x}} - e^{-\mathbf{x}}}{e^{\mathbf{x}} + e^{-\mathbf{x}}}"
            ),
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = (1 - \mathbf{y}^2) \odot \nabla_{\mathbf{y}}\mathcal{L}",
        ),
    )
    reg.register_module(
        "GELU",
        MathBlockDefinition(
            role="activation",
            label="GELU",
            symbolic=r"\mathbf{y} = \mathbf{x} \odot \Phi(\mathbf{x})",
            backward=r"\frac{\partial y_i}{\partial x_i} = \Phi(x_i) + x_i\,\phi(x_i)",
            glossary={r"\Phi": "Standard normal CDF", r"\phi": "Standard normal PDF"},
        ),
    )
    reg.register_module(
        "SiLU",
        MathBlockDefinition(
            role="activation",
            label="SiLU",
            symbolic=r"\mathbf{y} = \mathbf{x} \odot \sigma(\mathbf{x})",
            backward=r"\frac{\partial y_i}{\partial x_i} = \sigma(x_i) + x_i\sigma(x_i)(1 - \sigma(x_i))",
        ),
    )
    reg.register_module(
        "ELU",
        MathBlockDefinition(
            role="activation",
            label="ELU",
            symbolic=r"y_i = \begin{cases} x_i & x_i > 0 \\ \alpha(e^{x_i} - 1) & x_i \le 0 \end{cases}",
            backward=(
                r"\frac{\partial y_i}{\partial x_i} = "
                r"\begin{cases} 1 & x_i > 0 \\ y_i + \alpha & x_i \le 0 \end{cases}"
            ),
        ),
    )
    reg.register_module(
        "SELU",
        MathBlockDefinition(
            role="activation",
            label="SELU",
            symbolic=r"y_i = \lambda \begin{cases} x_i & x_i > 0 \\ \alpha(e^{x_i} - 1) & x_i \le 0 \end{cases}",
            backward=(
                r"\frac{\partial y_i}{\partial x_i} = "
                r"\lambda \begin{cases} 1 & x_i > 0 \\ \alpha e^{x_i} & x_i \le 0 \end{cases}"
            ),
        ),
    )
    reg.register_module(
        "Softplus",
        MathBlockDefinition(
            role="activation",
            label="Softplus",
            symbolic=r"y_i = \frac{1}{\beta}\log\!\left(1 + e^{\beta x_i}\right)",
            backward=r"\frac{\partial y_i}{\partial x_i} = \sigma(\beta x_i)",
        ),
    )
    reg.register_module(
        "Softmax",
        MathBlockDefinition(
            role="activation",
            label="Softmax",
            symbolic=r"y_i = \frac{e^{x_i}}{\sum_j e^{x_j}}",
            instantiated=_softmax_instantiated(False),
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{y} \odot "
                r"\left(\nabla_{\mathbf{y}}\mathcal{L} - "
                r"\langle\mathbf{y}, \nabla_{\mathbf{y}}\mathcal{L}\rangle\right)"
            ),
        ),
    )
    reg.register_module(
        "LogSoftmax",
        MathBlockDefinition(
            role="activation",
            label="LogSoftmax",
            symbolic=r"y_i = x_i - \log\!\left(\sum_j e^{x_j}\right)",
            instantiated=_softmax_instantiated(True),
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\nabla_{\mathbf{y}}\mathcal{L} - e^{\mathbf{y}}\sum_j (\nabla_{\mathbf{y}}\mathcal{L})_j"
            ),
        ),
    )

    for drop_name in ("Dropout", "Dropout1d", "Dropout2d", "Dropout3d"):
        reg.register_module(
            drop_name,
            MathBlockDefinition(
                role="regularization",
                label=drop_name,
                symbolic=(
                    r"\mathbf{y} = \frac{\mathbf{m}\odot\mathbf{x}}{1-p},"
                    r"\quad m_i\sim\operatorname{Bernoulli}(1-p)"
                ),
                instantiated=_dropout_instantiated,
                backward=r"\nabla_{\mathbf{x}}\mathcal{L} = \frac{\mathbf{m}}{1-p}\odot\nabla_{\mathbf{y}}\mathcal{L}",
            ),
        )
    reg.register_module(
        "Embedding",
        MathBlockDefinition(
            role="embedding",
            label="Embedding",
            symbolic=r"\mathbf{y}_t = E[x_t],\quad E\in\mathbb{R}^{V\times d}",
            backward=r"\nabla_{E[k]}\mathcal{L} = \sum_{t:\,x_t=k}\nabla_{\mathbf{y}_t}\mathcal{L}",
            glossary={r"E": "Embedding lookup matrix", r"x_t": "Discrete token index"},
        ),
    )
    reg.register_module(
        "Flatten",
        MathBlockDefinition(
            role="reshape",
            label="Flatten",
            symbolic=r"\mathbf{y} = \operatorname{vec}(\mathbf{x})",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\operatorname{reshape}(\nabla_{\mathbf{y}}\mathcal{L}, \operatorname{shape}(\mathbf{x}))"
            ),
        ),
    )
    reg.register_module(
        "Unflatten",
        MathBlockDefinition(
            role="reshape",
            label="Unflatten",
            symbolic=r"\mathbf{y} = \operatorname{unvec}(\mathbf{x})",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\operatorname{reshape}(\nabla_{\mathbf{y}}\mathcal{L}, \operatorname{shape}(\mathbf{x}))"
            ),
        ),
    )
    reg.register_module(
        "Identity",
        MathBlockDefinition(
            role="operation",
            label="Identity",
            symbolic=r"\mathbf{y} = \mathbf{x}",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = \nabla_{\mathbf{y}}\mathcal{L}",
        ),
    )
    for p_dims in (1, 2, 3):
        reg.register_module(
            f"MaxPool{p_dims}d",
            MathBlockDefinition(
                role="pooling",
                label=f"MaxPool{p_dims}d",
                symbolic=r"y_u = \max_{v\in\mathcal{K}_u} x_v",
                backward=r"\nabla_{x_v}\mathcal{L} = \sum_{u:\,v=\arg\max \mathcal{K}_u} \nabla_{y_u}\mathcal{L}",
            ),
        )
        reg.register_module(
            f"AvgPool{p_dims}d",
            MathBlockDefinition(
                role="pooling",
                label=f"AvgPool{p_dims}d",
                symbolic=r"y_u = \frac{1}{|\mathcal{K}_u|}\sum_{v\in\mathcal{K}_u} x_v",
                backward=(
                    r"\nabla_{x_v}\mathcal{L} = \sum_{u:\,v\in\mathcal{K}_u} "
                    r"\frac{1}{|\mathcal{K}_u|}\nabla_{y_u}\mathcal{L}"
                ),
            ),
        )
        reg.register_module(
            f"AdaptiveAvgPool{p_dims}d",
            MathBlockDefinition(
                role="pooling",
                label=f"AdaptiveAvgPool{p_dims}d",
                symbolic=r"y_u = \frac{1}{|\mathcal{K}_u|}\sum_{v\in\mathcal{K}_u} x_v",
                backward=(
                    r"\nabla_{x_v}\mathcal{L} = \sum_{u:\,v\in\mathcal{K}_u} "
                    r"\frac{1}{|\mathcal{K}_u|}\nabla_{y_u}\mathcal{L}"
                ),
            ),
        )


def _register_recurrent_and_attention(reg: MathCorpusRegistry) -> None:
    for rnn_name in ("RNN", "RNNCell"):
        reg.register_module(
            rnn_name,
            MathBlockDefinition(
                role="recurrent",
                label=rnn_name,
                symbolic=(
                    r"\mathbf{h}_t = \phi(W_{ih}\mathbf{x}_t + \mathbf{b}_{ih} "
                    r"+ W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_{hh})"
                ),
                backward=(
                    r"\text{Backpropagation Through Time (BPTT): } "
                    r"\nabla_{\mathbf{h}_{t-1}}\mathcal{L} = "
                    r"\frac{\partial\mathbf{h}_t}{\partial\mathbf{h}_{t-1}}^{\!\mathsf{T}}\nabla_{\mathbf{h}_t}\mathcal{L}"
                ),
            ),
        )
    for gru_name in ("GRU", "GRUCell"):
        reg.register_module(
            gru_name,
            MathBlockDefinition(
                role="recurrent",
                label=gru_name,
                symbolic=(
                    r"\mathbf{r}_t=\sigma(\dots),\;\mathbf{z}_t=\sigma(\dots),\;"
                    r"\mathbf{n}_t=\tanh(\dots),\;\mathbf{h}_t="
                    r"(1-\mathbf{z}_t)\odot\mathbf{n}_t+\mathbf{z}_t\odot\mathbf{h}_{t-1}"
                ),
                backward=r"\text{BPTT through reset } \mathbf{r}_t \text{ and update } \mathbf{z}_t \text{ gates}",
            ),
        )
    for lstm_name in ("LSTM", "LSTMCell"):
        reg.register_module(
            lstm_name,
            MathBlockDefinition(
                role="recurrent",
                label=lstm_name,
                symbolic=(
                    r"(\mathbf{i}_t,\mathbf{f}_t,\mathbf{g}_t,\mathbf{o}_t)="
                    r"(\sigma,\sigma,\tanh,\sigma)(W\mathbf{x}_t+U\mathbf{h}_{t-1}+\mathbf{b}),\;"
                    r"\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\mathbf{g}_t,\;"
                    r"\mathbf{h}_t=\mathbf{o}_t\odot\tanh(\mathbf{c}_t)"
                ),
                backward=(
                    r"\text{BPTT through cell state } "
                    r"\nabla_{\mathbf{c}_{t-1}}\mathcal{L} = "
                    r"\mathbf{f}_t \odot \nabla_{\mathbf{c}_t}\mathcal{L} + \dots"
                ),
            ),
        )
    reg.register_module(
        "MultiheadAttention",
        MathBlockDefinition(
            role="attention",
            label="MultiheadAttention",
            symbolic=(
                r"\operatorname{MHA}(Q,K,V)=\operatorname{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)W^O,\quad "
                r"\mathrm{head}_i=\operatorname{softmax}\!\left(\frac{QW_i^Q(KW_i^K)^{\mathsf{T}}}{\sqrt{d_k}}\right)VW_i^V"
            ),
            instantiated=_mha_instantiated,
            backward=(
                r"\text{Chain rule through } W^O,\text{ softmax attention weights } A_i,"
                r"\text{ and projections } W_i^Q,W_i^K,W_i^V"
            ),
            glossary={r"Q,K,V": "Query, Key, Value tensors", r"d_k": "Per-head dimension"},
        ),
    )
    reg.register_module(
        "TransformerEncoderLayer",
        MathBlockDefinition(
            role="attention",
            label="TransformerEncoderLayer",
            symbolic=(
                r"\mathbf{h} = \operatorname{Norm}(\mathbf{x} + \operatorname{MHA}(\mathbf{x})),\quad "
                r"\mathbf{y} = \operatorname{Norm}(\mathbf{h} + \operatorname{FFN}(\mathbf{h}))"
            ),
            backward=r"\text{Residual gradient splits cleanly across skip connection and sublayers}",
        ),
    )
    reg.register_module(
        "TransformerDecoderLayer",
        MathBlockDefinition(
            role="attention",
            label="TransformerDecoderLayer",
            symbolic=(
                r"\mathbf{y} = \operatorname{Norm}(\mathbf{h}_2 + \operatorname{FFN}(\mathbf{h}_2)),\;"
                r"\mathbf{h}_2=\operatorname{Norm}(\mathbf{h}_1+\operatorname{MHA}(\mathbf{h}_1,\mathbf{m})),\;"
                r"\mathbf{h}_1=\operatorname{Norm}(\mathbf{x}+\operatorname{MHA}(\mathbf{x}))"
            ),
            backward=r"\text{Chain rule across self-attention, cross-attention, and FFN residual paths}",
        ),
    )


def _register_operations(reg: MathCorpusRegistry) -> None:
    ops = {
        "add": MathBlockDefinition(
            "merge",
            "Add",
            r"\mathbf{y} = \mathbf{x}_1 + \mathbf{x}_2",
            backward=(
                r"\nabla_{\mathbf{x}_1}\mathcal{L} = \nabla_{\mathbf{y}}\mathcal{L},\quad "
                r"\nabla_{\mathbf{x}_2}\mathcal{L} = \nabla_{\mathbf{y}}\mathcal{L}"
            ),
        ),
        "sub": MathBlockDefinition(
            "merge",
            "Subtract",
            r"\mathbf{y} = \mathbf{x}_1 - \mathbf{x}_2",
            backward=(
                r"\nabla_{\mathbf{x}_1}\mathcal{L} = \nabla_{\mathbf{y}}\mathcal{L},\quad "
                r"\nabla_{\mathbf{x}_2}\mathcal{L} = -\nabla_{\mathbf{y}}\mathcal{L}"
            ),
        ),
        "mul": MathBlockDefinition(
            "operation",
            "Multiply",
            r"\mathbf{y} = \mathbf{x}_1 \odot \mathbf{x}_2",
            backward=(
                r"\nabla_{\mathbf{x}_1}\mathcal{L} = \mathbf{x}_2 \odot \nabla_{\mathbf{y}}\mathcal{L},\quad "
                r"\nabla_{\mathbf{x}_2}\mathcal{L} = \mathbf{x}_1 \odot \nabla_{\mathbf{y}}\mathcal{L}"
            ),
        ),
        "truediv": MathBlockDefinition(
            "operation",
            "Divide",
            r"\mathbf{y} = \mathbf{x}_1 \oslash \mathbf{x}_2",
            backward=(
                r"\nabla_{\mathbf{x}_1}\mathcal{L} = \frac{\nabla_{\mathbf{y}}\mathcal{L}}{\mathbf{x}_2},\quad "
                r"\nabla_{\mathbf{x}_2}\mathcal{L} = "
                r"-\frac{\mathbf{x}_1 \odot \nabla_{\mathbf{y}}\mathcal{L}}{\mathbf{x}_2^2}"
            ),
        ),
        "pow": MathBlockDefinition(
            "operation",
            "Power",
            r"\mathbf{y} = \mathbf{x}^p",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = p\mathbf{x}^{p-1} \odot \nabla_{\mathbf{y}}\mathcal{L}",
        ),
        "neg": MathBlockDefinition(
            "operation",
            "Negate",
            r"\mathbf{y} = -\mathbf{x}",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = -\nabla_{\mathbf{y}}\mathcal{L}",
        ),
        "matmul": MathBlockDefinition(
            "operation",
            "MatMul",
            r"Y = A B",
            backward=(
                r"\nabla_A\mathcal{L} = (\nabla_Y\mathcal{L}) B^{\mathsf{T}},\quad "
                r"\nabla_B\mathcal{L} = A^{\mathsf{T}}(\nabla_Y\mathcal{L})"
            ),
        ),
        "bmm": MathBlockDefinition(
            "operation",
            "BatchMatMul",
            r"Y_b = A_b B_b",
            backward=(
                r"\nabla_{A_b}\mathcal{L} = (\nabla_{Y_b}\mathcal{L}) B_b^{\mathsf{T}},\quad "
                r"\nabla_{B_b}\mathcal{L} = A_b^{\mathsf{T}}(\nabla_{Y_b}\mathcal{L})"
            ),
        ),
        "mm": MathBlockDefinition(
            "operation",
            "MatMul",
            r"Y = A B",
            backward=(
                r"\nabla_A\mathcal{L} = (\nabla_Y\mathcal{L}) B^{\mathsf{T}},\quad "
                r"\nabla_B\mathcal{L} = A^{\mathsf{T}}(\nabla_Y\mathcal{L})"
            ),
        ),
        "mv": MathBlockDefinition(
            "operation",
            "MatVec",
            r"\mathbf{y} = A \mathbf{x}",
            backward=(
                r"\nabla_A\mathcal{L} = (\nabla_{\mathbf{y}}\mathcal{L})\mathbf{x}^{\mathsf{T}},\quad "
                r"\nabla_{\mathbf{x}}\mathcal{L} = A^{\mathsf{T}}\nabla_{\mathbf{y}}\mathcal{L}"
            ),
        ),
        "einsum": MathBlockDefinition(
            "operation",
            "Einsum",
            r"Y = \operatorname{einsum}(\text{subscripts}; \mathbf{x}_1,\ldots,\mathbf{x}_m)",
            backward=r"\text{Adjoint tensor contraction over complimentary indices}",
        ),
        "linear": MathBlockDefinition(
            "learnable",
            "Linear (F)",
            r"\mathbf{y} = \mathbf{x}W^{\mathsf{T}} + \mathbf{b}",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = (\nabla_{\mathbf{y}}\mathcal{L})W,\quad "
                r"\nabla_W\mathcal{L} = (\nabla_{\mathbf{y}}\mathcal{L})^{\mathsf{T}}\mathbf{x}"
            ),
        ),
        "conv1d": MathBlockDefinition(
            "learnable",
            "Conv1d (F)",
            r"\mathbf{y}_c = \sum_j (\mathbf{x}_j \star W_{c,j}) + b_c",
        ),
        "conv2d": MathBlockDefinition(
            "learnable",
            "Conv2d (F)",
            r"\mathbf{y}_c = \sum_j (\mathbf{x}_j \star W_{c,j}) + b_c",
        ),
        "conv3d": MathBlockDefinition(
            "learnable",
            "Conv3d (F)",
            r"\mathbf{y}_c = \sum_j (\mathbf{x}_j \star W_{c,j}) + b_c",
        ),
        "relu": MathBlockDefinition(
            "activation",
            "ReLU",
            r"\mathbf{y} = \max(0, \mathbf{x})",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\mathbf{1}_{\{\mathbf{x}>0\}} \odot \nabla_{\mathbf{y}}\mathcal{L}"
            ),
        ),
        "gelu": MathBlockDefinition(
            "activation",
            "GELU",
            r"\mathbf{y} = \mathbf{x}\odot\Phi(\mathbf{x})",
            backward=r"\frac{\partial y_i}{\partial x_i} = \Phi(x_i) + x_i\phi(x_i)",
        ),
        "silu": MathBlockDefinition(
            "activation",
            "SiLU",
            r"\mathbf{y} = \mathbf{x}\odot\sigma(\mathbf{x})",
            backward=r"\frac{\partial y_i}{\partial x_i} = \sigma(x_i) + x_i\sigma(x_i)(1-\sigma(x_i))",
        ),
        "sigmoid": MathBlockDefinition(
            "activation",
            "Sigmoid",
            r"\mathbf{y} = \sigma(\mathbf{x}) = \frac{1}{1+e^{-\mathbf{x}}}",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\mathbf{y}\odot(1-\mathbf{y})\odot\nabla_{\mathbf{y}}\mathcal{L}"
            ),
        ),
        "tanh": MathBlockDefinition(
            "activation",
            "Tanh",
            r"\mathbf{y} = \tanh(\mathbf{x})",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = (1-\mathbf{y}^2)\odot\nabla_{\mathbf{y}}\mathcal{L}",
        ),
        "softmax": MathBlockDefinition(
            "activation",
            "Softmax",
            r"y_i = \frac{e^{x_i}}{\sum_j e^{x_j}}",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\mathbf{y}\odot(\nabla_{\mathbf{y}}\mathcal{L} - "
                r"\langle\mathbf{y},\nabla_{\mathbf{y}}\mathcal{L}\rangle)"
            ),
        ),
        "log_softmax": MathBlockDefinition(
            "activation",
            "LogSoftmax",
            r"y_i = x_i - \log\sum_j e^{x_j}",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\nabla_{\mathbf{y}}\mathcal{L} - e^{\mathbf{y}}\sum_j (\nabla_{\mathbf{y}}\mathcal{L})_j"
            ),
        ),
        "layer_norm": MathBlockDefinition(
            "normalization",
            "LayerNorm (F)",
            r"\mathbf{y} = \boldsymbol{\gamma}\odot"
            r"\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\varepsilon}}+\boldsymbol{\beta}",
        ),
        "batch_norm": MathBlockDefinition(
            "normalization",
            "BatchNorm (F)",
            r"y_c = \gamma_c\frac{x_c-\mu_c}{\sqrt{\sigma_c^2+\varepsilon}}+\beta_c",
        ),
        "dropout": MathBlockDefinition(
            "regularization",
            "Dropout (F)",
            r"\mathbf{y} = \frac{\mathbf{m}\odot\mathbf{x}}{1-p}",
        ),
        "scaled_dot_product_attention": MathBlockDefinition(
            "attention",
            "Scaled Dot-Product Attention",
            (
                r"\operatorname{Attn}(Q,K,V) = "
                r"\operatorname{softmax}\!\left(\frac{QK^{\mathsf{T}}}{\sqrt{d_k}} + M\right)V"
            ),
            backward=(
                r"\nabla_V\mathcal{L} = P^{\mathsf{T}}\nabla_O\mathcal{L},\;"
                r"\nabla_P\mathcal{L}=(\nabla_O\mathcal{L})V^{\mathsf{T}},\;"
                r"\text{where } P=\operatorname{softmax}(QK^{\mathsf{T}}/\sqrt{d_k})"
            ),
        ),
        "cat": MathBlockDefinition(
            "merge",
            "Concatenate",
            r"\mathbf{y} = [\mathbf{x}_1 \parallel \cdots \parallel \mathbf{x}_m]",
            backward=r"\nabla_{\mathbf{x}_k}\mathcal{L} = \operatorname{slice}_k(\nabla_{\mathbf{y}}\mathcal{L})",
        ),
        "stack": MathBlockDefinition(
            "merge",
            "Stack",
            r"\mathbf{y} = \operatorname{stack}(\mathbf{x}_1,\ldots,\mathbf{x}_m)",
            backward=r"\nabla_{\mathbf{x}_k}\mathcal{L} = \operatorname{unstack}_k(\nabla_{\mathbf{y}}\mathcal{L})",
        ),
        "split": MathBlockDefinition(
            "reshape",
            "Split",
            r"(\mathbf{y}_1,\ldots,\mathbf{y}_m) = \operatorname{split}(\mathbf{x})",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\operatorname{concat}(\nabla_{\mathbf{y}_1}\mathcal{L},\ldots,\nabla_{\mathbf{y}_m}\mathcal{L})"
            ),
        ),
        "chunk": MathBlockDefinition(
            "reshape",
            "Chunk",
            r"(\mathbf{y}_1,\ldots,\mathbf{y}_m) = \operatorname{chunk}(\mathbf{x})",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\operatorname{concat}(\nabla_{\mathbf{y}_1}\mathcal{L},\ldots,\nabla_{\mathbf{y}_m}\mathcal{L})"
            ),
        ),
        "reshape": MathBlockDefinition(
            "reshape",
            "Reshape",
            r"\mathbf{y} = \operatorname{reshape}(\mathbf{x})",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\operatorname{reshape}(\nabla_{\mathbf{y}}\mathcal{L}, \operatorname{shape}(\mathbf{x}))"
            ),
        ),
        "view": MathBlockDefinition(
            "reshape",
            "View",
            r"\mathbf{y} = \operatorname{view}(\mathbf{x})",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\operatorname{view}(\nabla_{\mathbf{y}}\mathcal{L}, \operatorname{shape}(\mathbf{x}))"
            ),
        ),
        "flatten": MathBlockDefinition(
            "reshape",
            "Flatten",
            r"\mathbf{y} = \operatorname{vec}(\mathbf{x})",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\operatorname{reshape}(\nabla_{\mathbf{y}}\mathcal{L}, \operatorname{shape}(\mathbf{x}))"
            ),
        ),
        "permute": MathBlockDefinition(
            "reshape",
            "Permute",
            r"\mathbf{y} = \operatorname{permute}(\mathbf{x}, \pi)",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\operatorname{permute}(\nabla_{\mathbf{y}}\mathcal{L}, \pi^{-1})"
            ),
        ),
        "transpose": MathBlockDefinition(
            "reshape",
            "Transpose",
            r"\mathbf{y} = \mathbf{x}^{\mathsf{T}}",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = (\nabla_{\mathbf{y}}\mathcal{L})^{\mathsf{T}}",
        ),
        "t": MathBlockDefinition(
            "reshape",
            "Transpose",
            r"Y = X^{\mathsf{T}}",
            backward=r"\nabla_X\mathcal{L} = (\nabla_Y\mathcal{L})^{\mathsf{T}}",
        ),
        "squeeze": MathBlockDefinition(
            "reshape",
            "Squeeze",
            r"\mathbf{y} = \operatorname{squeeze}(\mathbf{x})",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = \operatorname{unsqueeze}(\nabla_{\mathbf{y}}\mathcal{L})",
        ),
        "unsqueeze": MathBlockDefinition(
            "reshape",
            "Unsqueeze",
            r"\mathbf{y} = \operatorname{unsqueeze}(\mathbf{x})",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = \operatorname{squeeze}(\nabla_{\mathbf{y}}\mathcal{L})",
        ),
        "mean": MathBlockDefinition(
            "reduction",
            "Mean",
            r"y = \frac{1}{|I|}\sum_{i\in I} x_i",
            backward=r"\nabla_{x_i}\mathcal{L} = \frac{1}{|I|}\nabla_y\mathcal{L}",
        ),
        "sum": MathBlockDefinition(
            "reduction",
            "Sum",
            r"y = \sum_{i\in I} x_i",
            backward=r"\nabla_{x_i}\mathcal{L} = \nabla_y\mathcal{L}",
        ),
        "prod": MathBlockDefinition(
            "reduction",
            "Product",
            r"y = \prod_{i\in I} x_i",
            backward=r"\nabla_{x_i}\mathcal{L} = \left(\prod_{j\ne i} x_j\right)\nabla_y\mathcal{L}",
        ),
        "var": MathBlockDefinition(
            "reduction",
            "Variance",
            r"y = \frac{1}{|I|-\nu}\sum_{i\in I}(x_i - \bar{x})^2",
            backward=r"\nabla_{x_i}\mathcal{L} = \frac{2(x_i-\bar{x})}{|I|-\nu}\nabla_y\mathcal{L}",
        ),
        "std": MathBlockDefinition(
            "reduction",
            "StdDev",
            r"y = \sqrt{\operatorname{Var}(\mathbf{x})}",
            backward=r"\nabla_{x_i}\mathcal{L} = \frac{x_i-\bar{x}}{(|I|-\nu)\,y}\nabla_y\mathcal{L}",
        ),
        "norm": MathBlockDefinition(
            "reduction",
            "Norm",
            r"y = \|\mathbf{x}\|_p = \left(\sum_i |x_i|^p\right)^{1/p}",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = \frac{\mathbf{x}}{\|\mathbf{x}\|_2}\nabla_y\mathcal{L}\;(p=2)",
        ),
        "max": MathBlockDefinition(
            "reduction",
            "Max",
            r"y = \max_i x_i",
            backward=r"\nabla_{x_i}\mathcal{L} = \mathbf{1}_{\{i=\arg\max x\}} \nabla_y\mathcal{L}",
        ),
        "min": MathBlockDefinition(
            "reduction",
            "Min",
            r"y = \min_i x_i",
            backward=r"\nabla_{x_i}\mathcal{L} = \mathbf{1}_{\{i=\arg\min x\}} \nabla_y\mathcal{L}",
        ),
        "exp": MathBlockDefinition(
            "operation",
            "Exp",
            r"\mathbf{y} = e^{\mathbf{x}}",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{y} \odot \nabla_{\mathbf{y}}\mathcal{L}",
        ),
        "log": MathBlockDefinition(
            "operation",
            "Log",
            r"\mathbf{y} = \ln(\mathbf{x})",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = \frac{\nabla_{\mathbf{y}}\mathcal{L}}{\mathbf{x}}",
        ),
        "sqrt": MathBlockDefinition(
            "operation",
            "Sqrt",
            r"\mathbf{y} = \sqrt{\mathbf{x}}",
            backward=r"\nabla_{\mathbf{x}}\mathcal{L} = \frac{\nabla_{\mathbf{y}}\mathcal{L}}{2\sqrt{\mathbf{x}}}",
        ),
        "rsqrt": MathBlockDefinition(
            "operation",
            "Rsqrt",
            r"\mathbf{y} = \mathbf{x}^{-1/2}",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"-\frac{1}{2}\mathbf{x}^{-3/2}\odot\nabla_{\mathbf{y}}\mathcal{L}"
            ),
        ),
        "abs": MathBlockDefinition(
            "operation",
            "Abs",
            r"\mathbf{y} = |\mathbf{x}|",
            backward=(
                r"\nabla_{\mathbf{x}}\mathcal{L} = "
                r"\operatorname{sign}(\mathbf{x})\odot\nabla_{\mathbf{y}}\mathcal{L}"
            ),
        ),
        "clamp": MathBlockDefinition(
            "operation",
            "Clamp",
            r"y_i = \min(\max(x_i, a), b)",
            backward=r"\nabla_{x_i}\mathcal{L} = \mathbf{1}_{\{a < x_i < b\}}\nabla_{y_i}\mathcal{L}",
        ),
        "where": MathBlockDefinition(
            "operation",
            "Where",
            r"y_i = \begin{cases} a_i & c_i \\ b_i & \neg c_i \end{cases}",
            backward=(
                r"\nabla_{a_i}\mathcal{L}=\mathbf{1}_{c_i}\nabla_{y_i}\mathcal{L},\;"
                r"\nabla_{b_i}\mathcal{L}=\mathbf{1}_{\neg c_i}\nabla_{y_i}\mathcal{L}"
            ),
        ),
        "getitem": MathBlockDefinition(
            "reshape",
            "Index / Slice",
            r"\mathbf{y} = \mathbf{x}[\text{idx}]",
            backward=r"\text{Scatter-add } \nabla_{\mathbf{y}}\mathcal{L} \text{ back to selected indices}",
        ),
    }
    for target, definition in ops.items():
        reg.register_operation(target, definition)


def _register_losses_optimizers_schedulers(reg: MathCorpusRegistry) -> None:
    losses = {
        "MSELoss": MathBlockDefinition(
            "loss",
            "MSELoss",
            r"\mathcal{L} = \frac{1}{N}\sum_{n=1}^{N}\|\hat{\mathbf{y}}_n - \mathbf{y}_n\|_2^2",
            instantiated=_loss_instantiated(r"\|\hat{\mathbf{y}}_n - \mathbf{y}_n\|_2^2"),
            backward=r"\nabla_{\hat{\mathbf{y}}_n}\mathcal{L} = \frac{2}{N}(\hat{\mathbf{y}}_n - \mathbf{y}_n)",
        ),
        "L1Loss": MathBlockDefinition(
            "loss",
            "L1Loss",
            r"\mathcal{L} = \frac{1}{N}\sum_{n=1}^{N}|\hat{y}_n - y_n|",
            instantiated=_loss_instantiated(r"|\hat{y}_n - y_n|"),
            backward=r"\nabla_{\hat{y}_n}\mathcal{L} = \frac{1}{N}\operatorname{sign}(\hat{y}_n - y_n)",
        ),
        "SmoothL1Loss": MathBlockDefinition(
            "loss",
            "SmoothL1Loss",
            (
                r"\ell_n = \begin{cases} \frac{0.5(\hat{y}_n - y_n)^2}{\beta} & |\hat{y}_n - y_n| < \beta \\ "
                r"|\hat{y}_n - y_n| - 0.5\beta & \text{otherwise} \end{cases}"
            ),
            backward=r"\text{Piecewise linear/constant gradient bounded by } \pm 1",
        ),
        "CrossEntropyLoss": MathBlockDefinition(
            "loss",
            "CrossEntropyLoss",
            r"\mathcal{L} = -\frac{1}{N}\sum_{n=1}^{N}\log\frac{e^{z_{n,y_n}}}{\sum_{c=1}^{C} e^{z_{n,c}}}",
            instantiated=_loss_instantiated(r"-\log\operatorname{softmax}(\mathbf{z}_n)_{y_n}"),
            backward=(
                r"\nabla_{\mathbf{z}_n}\mathcal{L} = "
                r"\frac{1}{N}\left(\operatorname{softmax}(\mathbf{z}_n) - \mathbf{e}_{y_n}\right)"
            ),
            glossary={r"\mathbf{z}_n": "Unnormalized logits", r"\mathbf{e}_{y_n}": "One-hot target vector"},
        ),
        "NLLLoss": MathBlockDefinition(
            "loss",
            "NLLLoss",
            r"\mathcal{L} = -\frac{1}{N}\sum_{n=1}^{N} \log p_{n,y_n}",
            instantiated=_loss_instantiated(r"-\log p_{n, y_n}"),
            backward=r"\nabla_{\log p_n}\mathcal{L} = -\frac{1}{N}\mathbf{e}_{y_n}",
        ),
        "BCELoss": MathBlockDefinition(
            "loss",
            "BCELoss",
            r"\mathcal{L} = -\frac{1}{N}\sum_{n=1}^{N}\left[y_n\log\hat{y}_n + (1-y_n)\log(1-\hat{y}_n)\right]",
            instantiated=_loss_instantiated(r"-[y_n\log\hat{y}_n + (1-y_n)\log(1-\hat{y}_n)]"),
            backward=r"\nabla_{\hat{y}_n}\mathcal{L} = \frac{1}{N}\frac{\hat{y}_n - y_n}{\hat{y}_n(1-\hat{y}_n)}",
        ),
        "BCEWithLogitsLoss": MathBlockDefinition(
            "loss",
            "BCEWithLogitsLoss",
            r"\mathcal{L} = -\frac{1}{N}\sum_{n=1}^{N}\left[y_n\log\sigma(z_n) + (1-y_n)\log(1-\sigma(z_n))\right]",
            instantiated=_loss_instantiated(r"-[y_n\log\sigma(z_n) + (1-y_n)\log(1-\sigma(z_n))]"),
            backward=r"\nabla_{z_n}\mathcal{L} = \frac{1}{N}(\sigma(z_n) - y_n)",
        ),
        "KLDivLoss": MathBlockDefinition(
            "loss",
            "KLDivLoss",
            r"\mathcal{L} = \sum_n y_n(\log y_n - \hat{z}_n)",
            backward=r"\nabla_{\hat{z}_n}\mathcal{L} = -y_n",
        ),
    }
    for name, definition in losses.items():
        reg.register_loss(name, definition)

    reg.register_optimizer(
        "SGD",
        MathBlockDefinition(
            "optimizer",
            "SGD",
            (
                r"\mathbf{v}_{t+1} = \mu\mathbf{v}_t + \nabla_\Theta\mathcal{L} + \lambda\Theta_t,\quad "
                r"\Theta_{t+1} = \Theta_t - \eta_t\mathbf{v}_{t+1}"
            ),
            instantiated=_sgd_instantiated,
            backward=(
                r"\text{First-order gradient descent with optional momentum } "
                r"\mu \text{ and weight decay } \lambda"
            ),
        ),
    )
    reg.register_optimizer(
        "Adam",
        MathBlockDefinition(
            "optimizer",
            "Adam",
            (
                r"\mathbf{m}_t=\beta_1\mathbf{m}_{t-1}+(1-\beta_1)\mathbf{g}_t,\;"
                r"\mathbf{v}_t=\beta_2\mathbf{v}_{t-1}+(1-\beta_2)\mathbf{g}_t^2,\;"
                r"\Theta_{t+1}=\Theta_t - \eta_t\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\varepsilon}"
            ),
            instantiated=_adam_instantiated(decoupled=False),
            backward=r"\text{Adaptive first/second moment gradient update}",
        ),
    )
    reg.register_optimizer(
        "AdamW",
        MathBlockDefinition(
            "optimizer",
            "AdamW",
            (
                r"\Theta_{t+1} = (1 - \eta_t\lambda)\Theta_t - "
                r"\eta_t\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\varepsilon}"
            ),
            instantiated=_adam_instantiated(decoupled=True),
            backward=r"\text{Adam with decoupled weight decay } \lambda",
        ),
    )
    reg.register_optimizer(
        "RMSprop",
        MathBlockDefinition(
            "optimizer",
            "RMSprop",
            (
                r"\mathbf{v}_t = \alpha\mathbf{v}_{t-1} + (1-\alpha)\mathbf{g}_t^2,\quad "
                r"\Theta_{t+1} = \Theta_t - \eta_t\frac{\mathbf{g}_t}{\sqrt{\mathbf{v}_t}+\varepsilon}"
            ),
            backward=r"\text{Exponentially weighted moving average of squared gradients}",
        ),
    )
    reg.register_optimizer(
        "Adagrad",
        MathBlockDefinition(
            "optimizer",
            "Adagrad",
            (
                r"G_t = G_{t-1} + \mathbf{g}_t \odot \mathbf{g}_t,\quad "
                r"\Theta_{t+1} = \Theta_t - \frac{\eta_t}{\sqrt{G_t} + \varepsilon}\odot\mathbf{g}_t"
            ),
            backward=r"\text{Accumulated squared-gradient scaling per coordinate}",
        ),
    )

    reg.register_scheduler(
        "StepLR",
        MathBlockDefinition(
            "scheduler",
            "StepLR",
            r"\eta_t = \eta_0 \gamma^{\lfloor t / s \rfloor}",
            backward=r"\text{Decays } \eta \text{ by } \gamma \text{ every } s \text{ epochs/steps}",
        ),
    )
    reg.register_scheduler(
        "ExponentialLR",
        MathBlockDefinition(
            "scheduler",
            "ExponentialLR",
            r"\eta_t = \eta_0 \gamma^t",
            backward=r"\text{Exponential decay of learning rate by factor } \gamma",
        ),
    )
    reg.register_scheduler(
        "CosineAnnealingLR",
        MathBlockDefinition(
            "scheduler",
            "CosineAnnealingLR",
            (
                r"\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max}-\eta_{\min})"
                r"\left(1 + \cos\!\left(\frac{t\pi}{T_{\max}}\right)\right)"
            ),
            backward=r"\text{Smooth cosine decay from } \eta_{\max} \text{ to } \eta_{\min}",
        ),
    )
    reg.register_scheduler(
        "ReduceLROnPlateau",
        MathBlockDefinition(
            "scheduler",
            "ReduceLROnPlateau",
            r"\eta \leftarrow \max(\eta_{\min}, \gamma\eta)\text{ when monitored metric stagnates}",
            backward=r"\text{Metric-adaptive step-size reduction}",
        ),
    )


def _build_default_corpus_registry() -> MathCorpusRegistry:
    reg = MathCorpusRegistry()
    _register_core_modules(reg)
    _register_activations_and_structure(reg)
    _register_recurrent_and_attention(reg)
    _register_operations(reg)
    _register_losses_optimizers_schedulers(reg)
    return reg


CORPUS_REGISTRY = _build_default_corpus_registry()


def register_math_block(
    key: str,
    *,
    role: str,
    label: str,
    symbolic: str | SpecFactory,
    instantiated: str | SpecFactory | None = None,
    backward: str | SpecFactory | None = None,
    glossary: Dict[str, str] | GlossaryFactory | None = None,
    kind: str = "module",
    math_status: str = "specialized",
    notes: Tuple[str, ...] = (),
    replace: bool = False,
) -> None:
    """Register a custom multi-granularity mathematical block in ``CORPUS_REGISTRY``.

    Args:
        key: Exact PyTorch class name (for ``kind="module"``, ``"loss"``,
            ``"optimizer"``, or ``"scheduler"``) or function/method name (for
            ``kind="operation"``).
        role: Semantic role assigned in the viewer and layout.
        label: Human-readable mathematical title shown on the block.
        symbolic: LaTeX formula string or callable ``(subject, ctx) -> str``.
        instantiated: Optional concrete LaTeX string/factory substituting
            hyperparameters or tensor dimensions.
        backward: Optional backward Jacobian/gradient rule string/factory.
        glossary: Optional mapping of TeX symbols to explanations.
        kind: Registry bucket: ``"module"``, ``"operation"``, ``"loss"``,
            ``"optimizer"``, or ``"scheduler"``.
        math_status: Truthfulness tag (e.g. ``"specialized"`` or ``"exact"``).
        notes: Optional tuple of margin annotations rendered in the Inspector.
        replace: Set ``True`` to overwrite an existing built-in definition.

    Raises:
        ValueError: If *kind* is invalid or *key* already exists with
            ``replace=False``.
    """
    definition = MathBlockDefinition(
        role=role,
        label=label,
        symbolic=symbolic,
        instantiated=instantiated,
        backward=backward,
        glossary=glossary or {},
        math_status=math_status,
        notes=notes,
    )
    if kind == "module":
        CORPUS_REGISTRY.register_module(key, definition, replace=replace)
    elif kind == "operation":
        CORPUS_REGISTRY.register_operation(key, definition, replace=replace)
    elif kind == "loss":
        CORPUS_REGISTRY.register_loss(key, definition, replace=replace)
    elif kind == "optimizer":
        CORPUS_REGISTRY.register_optimizer(key, definition, replace=replace)
    elif kind == "scheduler":
        CORPUS_REGISTRY.register_scheduler(key, definition, replace=replace)
    else:
        raise ValueError("kind must be 'module', 'operation', 'loss', 'optimizer', or 'scheduler'.")


__all__ = [
    "CORPUS_REGISTRY",
    "MathBlockDefinition",
    "MathCorpusRegistry",
    "build_domain_map",
    "register_math_block",
]
