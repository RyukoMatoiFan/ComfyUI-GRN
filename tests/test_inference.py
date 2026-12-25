from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from comfy_grn import nodes, runtime
from grn.models.grn import GRN0b
from grn.models.lora import FrozenInt8Linear
from grn.models.umt5 import t5


class TinyVAE(nn.Module):
    codebook_dim = 4

    def __init__(self, **kwargs):
        super().__init__()
        self.proj = nn.Conv3d(3, self.codebook_dim, 1, stride=(1, 16, 16))

    def encode_for_raw_features(self, x, **kwargs):
        return [self.proj(x)], None, None

    def decode(self, signal, **kwargs):
        assert signal.dtype == self.proj.weight.dtype
        return signal[:, :3]


class TinyText(nn.Embedding):
    def forward(self, ids, mask):
        return super().forward(ids)


@pytest.fixture
def make_bundle(monkeypatch):
    torch.manual_seed(17)
    args = runtime.default_args()
    args.text_channels = 8
    args.detail_scale_dim = TinyVAE.codebook_dim
    monkeypatch.setattr(runtime, "default_args", lambda: args)
    monkeypatch.setattr(runtime, "HBQ_Tokenizer", TinyVAE)
    monkeypatch.setattr(nodes, "_tokenizer_path", lambda path: "tokenizer")
    monkeypatch.setattr(t5, "umt5_xxl", lambda **kw: TinyText(2, 8, device="meta"))
    monkeypatch.setattr(torch, "load", lambda *a, **kw: TinyText(2, 8).bfloat16().state_dict())
    tokens = torch.ones(1, 2, dtype=torch.long)
    monkeypatch.setattr(t5, "HuggingfaceTokenizer", lambda **kw: lambda *a, **k: (tokens, tokens))

    def load(dtype="float32", chunks=1, int8=False, stream=False):
        model = GRN0b(
            depth=2, block_chunks=chunks, embed_dim=128, num_heads=1, num_key_value_heads=1,
            text_channels=8, video_frames=81, vae_local=TinyVAE(), other_args=args,
        )
        states = {"grn": model.bfloat16().state_dict(), "vae": TinyVAE().bfloat16().state_dict()}
        monkeypatch.setattr(runtime.comfy.utils, "load_torch_file", lambda path, **kw: states[path])
        return nodes.GRNLoader().load(
            "grn", "vae", "text", dtype, "none", "int8" if int8 else "none", low_vram=stream
        )[0]

    return load


def generate(bundle, steps, task="T2I", progress=None, interrupt=None):
    conditioning = runtime.encode_prompts(bundle, "scene", "noise", task)
    frame = torch.rand(1, 24, 32, 3) if task == "I2V" else None
    return runtime.generate(
        bundle, conditioning, "0.06M", "1:1 (square)", 0.25, 42, 3, 1, steps, 1,
        frame, progress, interrupt,
    )


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_single_chunk_schedule_and_dtype(make_bundle, dtype, monkeypatch):
    bundle = make_bundle(dtype)
    model = bundle.transformer.model
    assert model.text_proj.weight.dtype == getattr(torch, dtype)
    assert bundle.text_encoder.model.weight.dtype == getattr(torch, dtype)
    original = vars(bundle.args).copy()
    infer = Mock(wraps=model.autoregressive_infer)
    monkeypatch.setattr(model, "autoregressive_infer", infer)
    for steps in (4, 10):
        progress, interrupt = Mock(), Mock()
        images, fps = generate(bundle, steps, progress=progress, interrupt=interrupt)
        assert images.shape == (1, 16, 16, 3) and fps == 16
        assert torch.isfinite(images).all()
        args = infer.call_args.kwargs["args"]
        assert args is not bundle.args and vars(bundle.args) == original
        assert args.complexity_aware_Tmax == args.min_infer_steps == args.max_infer_steps == steps
        assert len(model.entrophy_statistics) == 1
        assert len(model.entrophy_statistics[0]) == interrupt.call_count == steps
        progress.assert_called_with(steps, steps)
    assert infer.call_args_list[0].kwargs["args"].complexity_aware_Tmax == 4


@pytest.mark.parametrize("steps", [0, 1])
def test_invalid_schedule(make_bundle, steps):
    with pytest.raises(ValueError, match="at least 2"):
        generate(make_bundle(), steps)


def test_streamed_int8_i2v_without_adapter(make_bundle, monkeypatch):
    bundle = make_bundle("bfloat16", chunks=2, int8=True, stream=True)
    model = bundle.streamed_model
    assert bundle.lora_config is None
    assert isinstance(model.word_embed, FrozenInt8Linear)
    assert model.word_embed.qweight.dtype == torch.int8
    assert "block_chunks" not in bundle.transformer.model
    events = []
    for name in ("text_encoder", "vae", "transformer"):
        patcher = getattr(bundle, name)
        monkeypatch.setattr(patcher, "detach", lambda n=name: events.append("-" + n))
    names = {bundle.text_encoder: "text_encoder", bundle.vae: "vae", bundle.transformer: "transformer"}

    def load(patchers, *, force_full_load):
        assert force_full_load
        patcher, = patchers
        events.append("+" + names[patcher])

    monkeypatch.setattr(runtime.model_management, "load_models_gpu", load)
    encode = Mock(wraps=bundle.vae.model.encode_for_raw_features)
    monkeypatch.setattr(bundle.vae.model, "encode_for_raw_features", encode)
    images, _ = generate(bundle, 2, "I2V", interrupt=lambda: events.append("sample"))
    encode.assert_called_once()
    assert images.shape == (2, 16, 16, 3)
    assert events == [
        "+text_encoder", "-text_encoder", "+vae", "-vae",
        "+transformer", "sample", "sample", "-transformer", "+vae", "-vae",
    ]


def test_stream_cleanup_on_error(make_bundle, monkeypatch):
    bundle = make_bundle(chunks=2, stream=True)
    model = bundle.streamed_model
    moves = []
    for index, chunk in enumerate(model.block_chunks):
        monkeypatch.setattr(chunk, "to", lambda device, i=index: moves.append((i, device)))
    bundle.transformer.offload_device = torch.device("cpu:1")
    detach = Mock()
    monkeypatch.setattr(bundle.transformer, "detach", detach)
    monkeypatch.setattr(model.block_chunks[1], "forward", Mock(side_effect=InterruptedError))
    with pytest.raises(InterruptedError):
        generate(bundle, 4)
    assert moves == [(i, torch.device(d)) for i in range(2) for d in ("cpu", "cpu:1")]
    detach.assert_called_once()
    assert not any(block.attn.caching for block in model.unregistered_blocks)
    assert all(t.device.type == "cpu" for t in model.rope2d_freqs_grid.values())


def test_interrupt_between_steps(make_bundle, monkeypatch):
    bundle = make_bundle(stream=True)
    unload = Mock()
    monkeypatch.setattr(runtime.model_management, "unload_model_and_clones", unload, raising=False)
    progress = Mock()
    with pytest.raises(InterruptedError):
        generate(bundle, 4, progress=progress, interrupt=Mock(side_effect=[None, InterruptedError]))
    progress.assert_called_once_with(1, 4)
    assert [call.args[0] for call in unload.call_args_list] == [bundle.text_encoder, bundle.transformer]
    assert not any(block.attn.caching for block in bundle.streamed_model.unregistered_blocks)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_autocast_selection(monkeypatch, dtype):
    patcher = Mock(load_device=torch.device("cuda"))
    autocast = Mock(return_value=nullcontext())
    monkeypatch.setattr(torch, "autocast", autocast)
    with runtime._loaded(patcher, dtype):
        if dtype == torch.float32:
            autocast.assert_not_called()
        else:
            autocast.assert_called_once_with(device_type="cuda", dtype=dtype)
    patcher.detach.assert_called_once()


def test_video_node_with_legacy_inputs(make_bundle):
    bundle = make_bundle()
    conditioning = runtime.encode_prompts(bundle, "scene", "noise", "T2V")
    video, = nodes.GRNGenerateVideo().generate_video(
        bundle, conditioning, "0.06M", "0.5625", 0.25, 42, 3, 1, 2, 1
    )
    frames, height, width, channels = video.images.shape
    assert width > height and frames == 2 and channels == 3
    assert video.frame_rate == 16
