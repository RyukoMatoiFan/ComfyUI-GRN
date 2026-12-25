"""Small, dependency-free LoRA implementation for GRN adapters."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LoRAConfig:
    rank: int
    alpha: float
    dropout: float = 0.0
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank


class LoRALinear(nn.Module):
    """A frozen Linear plus a trainable low-rank residual."""

    def __init__(self, base: nn.Linear, config: LoRAConfig):
        super().__init__()
        if config.rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {config.rank}")
        self.base = base
        self.rank = config.rank
        self.alpha = float(config.alpha)
        self.scaling = config.scaling
        self.dropout = nn.Dropout(config.dropout) if config.dropout else nn.Identity()
        factory_kwargs = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(torch.empty(config.rank, base.in_features, **factory_kwargs))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, config.rank, **factory_kwargs))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        self.base.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base(x)
        # F.linear naturally supports every leading shape used by GRN.
        update = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base + update.to(base.dtype) * self.scaling

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha:g}, scaling={self.scaling:g}"


class _FrozenInt8LinearFn(torch.autograd.Function):
    """Do not retain a dequantized weight for backward."""

    @staticmethod
    def forward(ctx, x, qweight, scale, bias):
        ctx.save_for_backward(qweight, scale)
        weight = qweight.to(dtype=x.dtype) * scale.to(dtype=x.dtype)
        return F.linear(x, weight, bias.to(dtype=x.dtype) if bias is not None else None)

    @staticmethod
    def backward(ctx, grad_output):
        qweight, scale = ctx.saved_tensors
        weight = qweight.to(dtype=grad_output.dtype) * scale.to(dtype=grad_output.dtype)
        return F.linear(grad_output, weight.t()), None, None, None


class FrozenInt8Linear(nn.Module):
    """Per-output-channel symmetric INT8 storage for a frozen Linear."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        if linear.weight.requires_grad:
            raise ValueError("FrozenInt8Linear can only quantize frozen weights")
        weight = linear.weight.detach().float()
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8).div_(127)
        qweight = weight.div(scale).round_().clamp_(-127, 127).to(torch.int8)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale.to(linear.weight.dtype))
        if linear.bias is None:
            self.register_buffer("frozen_bias", None)
        else:
            self.register_buffer("frozen_bias", linear.bias.detach().to(linear.weight.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FrozenInt8LinearFn.apply(x, self.qweight, self.scale, self.frozen_bias)

    @property
    def weight(self) -> torch.Tensor:
        # Compatibility for code that inspects a projection's weight.
        return self.qweight.to(self.scale.dtype) * self.scale

    @property
    def bias(self) -> torch.Tensor | None:
        return self.frozen_bias


def quantize_frozen_linears_int8(model: nn.Module) -> List[str]:
    """Replace every frozen Linear, including LoRA bases, with INT8 storage."""
    replaced: List[str] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if module.weight.requires_grad or (module.bias is not None and module.bias.requires_grad):
            continue
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, FrozenInt8Linear(module))
        replaced.append(name)
    return replaced


def _matches(name: str, targets: Sequence[str]) -> bool:
    return any(name == target or name.endswith("." + target) for target in targets)


def inject_lora(model: nn.Module, config: LoRAConfig) -> List[str]:
    """Freeze ``model`` and replace target Linear modules with LoRALinear."""
    model.requires_grad_(False)
    replaced: List[str] = []
    # Materialize the list because replacements mutate the module tree.
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not _matches(name, config.targets):
            continue
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, LoRALinear(module, config))
        replaced.append(name)
    if not replaced:
        raise ValueError(
            f"No Linear modules matched LoRA targets {list(config.targets)}. "
            "Check the adapter targets against model.named_modules()."
        )
    return replaced


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if name.endswith(".lora_A") or name.endswith(".lora_B")
    }


def adapter_payload(model: nn.Module, config: LoRAConfig) -> dict:
    return {
        "format": "grn_lora_v1",
        "config": {**asdict(config), "targets": list(config.targets)},
        "state_dict": lora_state_dict(model),
    }


def save_lora_adapter(path: str | Path, model: nn.Module, config: LoRAConfig) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(adapter_payload(model, config), path)


def load_lora_adapter(
    model: nn.Module,
    source: str | Path | Mapping,
    *,
    strict: bool = True,
) -> LoRAConfig:
    payload = torch.load(source, map_location="cpu", weights_only=True) if isinstance(source, (str, Path)) else source
    if "trainer" in payload and "lora_adapter" in payload["trainer"]:
        payload = payload["trainer"]["lora_adapter"]
    elif "lora_adapter" in payload:
        payload = payload["lora_adapter"]
    if payload.get("format") != "grn_lora_v1":
        raise ValueError("Not a GRN LoRA adapter (expected format=grn_lora_v1)")
    raw_config = payload["config"]
    config = LoRAConfig(
        rank=int(raw_config["rank"]),
        alpha=float(raw_config["alpha"]),
        dropout=float(raw_config.get("dropout", 0.0)),
        targets=tuple(raw_config["targets"]),
    )
    inject_lora(model, config)
    incompatible = model.load_state_dict(payload["state_dict"], strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing_lora = [
        key for key in incompatible.missing_keys
        if key.endswith(".lora_A") or key.endswith(".lora_B")
    ]
    if strict and (unexpected or missing_lora):
        raise RuntimeError(f"Invalid LoRA state: missing={missing_lora}, unexpected={unexpected}")
    return config


def parse_lora_targets(value: str | Iterable[str]) -> tuple[str, ...]:
    if not isinstance(value, str):
        return tuple(value)
    value = value.strip()
    if value.startswith("["):
        return tuple(json.loads(value))
    return tuple(item.strip() for item in value.split(",") if item.strip())
