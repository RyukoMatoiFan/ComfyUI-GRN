import torch
from torch import nn

from grn.models.lora import (
    FrozenInt8Linear,
    LoRAConfig,
    adapter_payload,
    inject_lora,
    load_lora_adapter,
    quantize_frozen_linears_int8,
)


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 6)
        self.o_proj = nn.Linear(6, 8)

    def forward(self, x):
        return self.o_proj(self.q_proj(x))


def test_lora_roundtrip():
    torch.manual_seed(1)
    model = TinyAttention()
    base_state = {key: value.clone() for key, value in model.state_dict().items()}
    config = LoRAConfig(rank=2, alpha=2, targets=("q_proj", "o_proj"))
    inject_lora(model, config)
    with torch.no_grad():
        model.q_proj.lora_B.fill_(0.25)
    x = torch.randn(2, 8)
    expected = model(x)

    restored = TinyAttention()
    restored.load_state_dict(base_state)
    assert load_lora_adapter(restored, adapter_payload(model, config)) == config
    torch.testing.assert_close(restored(x), expected)


def test_int8_frozen_base_executes():
    torch.manual_seed(3)
    model = TinyAttention().bfloat16()
    config = LoRAConfig(rank=2, alpha=2, targets=("q_proj", "o_proj"))
    inject_lora(model, config)
    assert quantize_frozen_linears_int8(model) == [
        "q_proj.base",
        "o_proj.base",
    ]
    assert isinstance(model.q_proj.base, FrozenInt8Linear)
    output = model(torch.randn(4, 8, dtype=torch.bfloat16))
    assert output.shape == (4, 8)
    assert torch.isfinite(output).all()


def test_standalone_int8_preserves_float32_bias_and_output():
    torch.manual_seed(7)
    model = TinyAttention().requires_grad_(False)
    x = torch.randn(4, 8)
    expected = model(x)
    assert quantize_frozen_linears_int8(model) == ["q_proj", "o_proj"]
    assert model.q_proj.bias.dtype == torch.float32
    torch.testing.assert_close(model(x), expected, atol=0.01, rtol=0.01)
