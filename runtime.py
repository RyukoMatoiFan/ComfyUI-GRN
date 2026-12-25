"""Loading and inference orchestration for the ComfyUI GRN nodes."""

from __future__ import annotations

import contextlib
import logging
import math
import re
from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

import comfy.model_management as model_management
import comfy.model_patcher
import comfy.utils

from grn.models.grn import GRN
from grn.models.basic import flash_attn_varlen_func
from grn.models.hbq_tokenizer import HBQ_Tokenizer
from grn.models.umt5.t5 import T5EncoderModel
from grn.models.lora import load_lora_adapter, quantize_frozen_linears_int8
from grn.models.rope import precompute_rope3d_freqs_grid
from grn.schedules import get_encode_decode_func
from grn.schedules.dynamic_resolution import (
    get_dynamic_resolution_meta,
    get_first_full_spatial_size_scale_index,
)


log = logging.getLogger(__name__)


@dataclass
class GRNBundle:
    transformer: comfy.model_patcher.ModelPatcher
    vae: comfy.model_patcher.ModelPatcher
    text_encoder: comfy.model_patcher.ModelPatcher
    text_wrapper: T5EncoderModel
    args: SimpleNamespace
    architecture: str
    lora_config: Any = None
    streamed_model: GRN | None = None


def default_args() -> SimpleNamespace:
    args = SimpleNamespace(
        video_frames=81,
        fps=16,
        video_fps=16,
        cfg_insertion_layer=0,
        vae_latent_dim=64,
        hbq_round=4,
        rope_type="3d",
        num_lvl=2,
        rope2d_normalized_by_hw=2,
        text_channels=4096,
        apply_spatial_patchify=0,
        h_div_w_template=1.0,
        checkpoint_type="torch",
        seed=42,
        bf16=1,
        dynamic_scale_schedule="GRN_vae_stride16",
        train_h_div_w_list="[]",
        max_infer_steps=50,
        min_infer_steps=50,
        temporal_compress_rate=4,
        cached_video_frames=81,
        duration_resolution=0.25,
        simple_text_proj=1,
        min_duration=-1,
        use_learnable_dim_proj=0,
        use_fsq_cls_head=1,
        use_feat_proj=0,
        use_clipwise_caption=0,
        use_ada_layer_norm=0,
        cfg_type="cfg_interval_0.0",
        add_scale_token=1,
        vae_encoder_out_type="feature_tanh",
        alpha=1004,
        refine_mode="ar_discrete_GRN_bit",
        add_class_token=0,
        resample_rand_labels_per_step=0,
        cfg_val=3.0,
        scale_repetition="",
        gt_leak=-1,
        use_refined_prompt=None,
        use_prompt_engineering=0,
        quality_prompt="",
        meta="",
        train_split_file="",
        n_sampes=1,
        use_slow_attn=flash_attn_varlen_func is None,
        complexity_aware_Tmin=10,
        complexity_aware_Tmax=50,
        complexity_aware_k=0,
        complexity_aware_b=50,
        complexity_aware_wp=5,
        snr_shift=1.0,
        tau=1.0,
        defer_vae_decode=True,
        progress_callback=None,
        interrupt_callback=None,
    )
    args.max_duration = (args.video_frames - 1) / 4
    args.num_of_label_value = args.num_lvl
    args.semantic_num_lvl = args.num_lvl
    args.detail_num_lvl = args.num_lvl
    args.semantic_scale_dim = args.vae_latent_dim
    args.detail_scale_dim = args.vae_latent_dim
    return args


def _load_state_dict(path: str) -> dict[str, torch.Tensor]:
    state = comfy.utils.load_torch_file(path, safe_load=True)
    if "trainer" in state and "gpt_fsdp" in state["trainer"]:
        state = state["trainer"]["gpt_fsdp"]
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Checkpoint does not contain a GRN state dict: {path}")
    return state


def _infer_architecture(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    q_keys = [key for key in state if key.endswith(".attn.q_proj.weight")]
    if not q_keys:
        raise ValueError("Could not identify GRN attention weights in checkpoint")
    match = re.match(r"block_chunks\.(\d+)\.module\.(\d+)\.", q_keys[0])
    if match is None:
        raise ValueError(f"Unsupported GRN block layout: {q_keys[0]}")
    chunks = 1 + max(
        int(key.split(".")[1])
        for key in q_keys
        if key.startswith("block_chunks.")
    )
    depth = len(q_keys)
    q_weight = state[q_keys[0]]
    embed_dim = q_weight.shape[1]
    head_dim = 128
    if embed_dim % head_dim:
        raise ValueError(f"Unsupported GRN embedding width: {embed_dim}")
    k_key = q_keys[0].replace(".q_proj.weight", ".k_proj.weight")
    up_key = q_keys[0].replace(".attn.q_proj.weight", ".mlp.up_proj.weight")
    num_heads = q_weight.shape[0] // head_dim
    num_kv_heads = state[k_key].shape[0] // head_dim
    mlp_ratio = state[up_key].shape[0] / embed_dim
    name = "GRN2b" if depth == 28 else "GRN8b" if depth == 36 else f"GRN-{depth}L"
    return {
        "name": name,
        "depth": depth,
        "block_chunks": chunks,
        "embed_dim": embed_dim,
        "num_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "mlp_ratio": mlp_ratio,
    }


def _patcher(module: torch.nn.Module, *, text: bool = False):
    patcher_cls = getattr(
        comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcher
    )
    offload = (
        model_management.text_encoder_offload_device()
        if text
        else model_management.unet_offload_device()
    )
    return patcher_cls(
        module,
        load_device=model_management.get_torch_device(),
        offload_device=offload,
    )


def load_bundle(
    transformer_path: str,
    vae_path: str,
    text_encoder_path: str,
    tokenizer_path: str,
    weight_dtype: str = "bfloat16",
    lora_path: str | None = None,
    lora_base_quantization: str = "none",
    low_vram: bool = False,
) -> GRNBundle:
    args = default_args()

    vae_payload = comfy.utils.load_torch_file(vae_path, safe_load=True)
    if "ema" in vae_payload:
        vae_state = vae_payload["ema"]
    elif "vae" in vae_payload:
        vae_state = vae_payload["vae"]
    else:
        vae_state = vae_payload
    with torch.device("meta"):
        vae = HBQ_Tokenizer(
            args=args,
            latent_channels=args.detail_scale_dim,
            encoder_out_type="feature_tanh",
        )
    vae.load_state_dict(vae_state, strict=True, assign=True)
    vae.eval().requires_grad_(False)
    if weight_dtype == "float32":
        vae.float()
    del vae_payload, vae_state

    transformer_state = _load_state_dict(transformer_path)
    arch = _infer_architecture(transformer_state)
    if weight_dtype not in ("bfloat16", "float32"):
        raise ValueError(f"Unsupported GRN weight dtype: {weight_dtype}")
    dtype = torch.bfloat16 if weight_dtype == "bfloat16" else torch.float32
    args.bf16 = int(dtype == torch.bfloat16)
    for key, value in transformer_state.items():
        if value.is_floating_point():
            transformer_state[key] = value.to(dtype)
    with torch.device("meta"):
        transformer = GRN(
            vae_local=vae,
            arch="qwen",
            qwen_qkvo_bias=False,
            depth=arch["depth"],
            block_chunks=arch["block_chunks"],
            embed_dim=arch["embed_dim"],
            num_heads=arch["num_heads"],
            num_key_value_heads=arch["num_key_value_heads"],
            mlp_ratio=arch["mlp_ratio"],
            text_channels=args.text_channels,
            text_maxlen=512,
            checkpointing="full-block",
            use_flex_attn=False,
            num_of_label_value=args.num_of_label_value,
            rope2d_normalized_by_hw=args.rope2d_normalized_by_hw,
            pn="0.41M",
            apply_spatial_patchify=args.apply_spatial_patchify,
            inference_mode=True,
            train_h_div_w_list=args.train_h_div_w_list,
            dynamic_scale_schedule=args.dynamic_scale_schedule,
            video_frames=args.video_frames,
            other_args=args,
        )
    transformer.load_state_dict(transformer_state, strict=True, assign=True)
    del transformer_state
    transformer.rope2d_freqs_grid = precompute_rope3d_freqs_grid(
        dim=arch["embed_dim"] // arch["num_heads"],
        rope2d_normalized_by_hw=args.rope2d_normalized_by_hw,
        activated_h_div_w_templates=transformer.train_h_div_w_list,
        max_scales=1010,
        max_frames=int(args.video_frames / args.temporal_compress_rate + 1),
        max_height=1800 // 8,
        max_width=1800 // 8,
        text_maxlen=512,
        args=args,
        device="cpu",
    )
    transformer.eval().requires_grad_(False)

    lora_config = None
    if lora_path:
        lora_config = load_lora_adapter(transformer, lora_path)
        transformer.eval().requires_grad_(False)
    if lora_base_quantization == "int8":
        quantize_frozen_linears_int8(transformer)

    # Keep streamed blocks outside the patcher's full-load traversal.
    resident = transformer
    if low_vram:
        resident = torch.nn.ModuleDict({
            name: module for name, module in transformer.named_children()
            if name != "block_chunks"
        })

    text_wrapper = T5EncoderModel(
        text_len=512,
        dtype=dtype,
        device=model_management.text_encoder_offload_device(),
        checkpoint_path=text_encoder_path,
        tokenizer_path=tokenizer_path,
        enable_fsdp=False,
    )

    return GRNBundle(
        transformer=_patcher(resident),
        streamed_model=transformer if low_vram else None,
        vae=_patcher(vae),
        text_encoder=_patcher(text_wrapper.model, text=True),
        text_wrapper=text_wrapper,
        args=args,
        architecture=arch["name"],
        lora_config=lora_config,
    )


@contextlib.contextmanager
def _loaded(patcher: comfy.model_patcher.ModelPatcher, dtype: torch.dtype):
    device = patcher.load_device
    autocast = (
        torch.autocast(device_type=device.type, dtype=dtype)
        if device.type == "cuda" and dtype != torch.float32
        else contextlib.nullcontext()
    )
    try:
        model_management.load_models_gpu([patcher], force_full_load=True)
        with torch.inference_mode(), autocast:
            yield patcher.model
    finally:
        unload = getattr(model_management, "unload_model_and_clones", None)
        if unload is None:
            patcher.detach()
        else:
            unload(patcher)


def parse_aspect_ratio_to_h_div_w(value: str | float) -> float:
    """Convert width:height labels or legacy numeric height/width values."""
    if isinstance(value, str) and ":" in value:
        width, height = map(float, value.partition("(")[0].split(":"))
        if width <= 0 or height <= 0:
            raise ValueError("Aspect ratio dimensions must be positive")
        ratio = height / width
    else:
        ratio = float(value)
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Aspect ratio must be finite and positive")
    return ratio


def _encode_one(wrapper: T5EncoderModel, prompt: str, device: torch.device):
    features = wrapper([prompt], device)
    lengths = [len(item) for item in features]
    cumulative = torch.tensor(
        [0, *np.cumsum(lengths).tolist()], dtype=torch.int32
    )
    compact = torch.cat(features, dim=0).float().cpu()
    return compact, lengths, cumulative, max(lengths)


def encode_prompts(bundle: GRNBundle, prompt: str, negative_prompt: str, task: str):
    prefix = f"<{task}>"
    if not prompt.startswith(("<T2I>", "<T2V>", "<I2V>")):
        prompt = prefix + prompt
    device = bundle.text_encoder.load_device
    with _loaded(bundle.text_encoder, bundle.text_wrapper.dtype):
        positive = _encode_one(bundle.text_wrapper, prompt, device)
        negative = _encode_one(bundle.text_wrapper, negative_prompt, device)
    return {
        "positive": positive,
        "negative": negative,
        "task": task,
        "prompt": prompt,
    }


def _move_condition(condition, device):
    compact, lengths, cumulative, maximum = condition
    return compact.to(device), lengths, cumulative.to(device), maximum


def generate(
    bundle: GRNBundle,
    conditioning: dict,
    resolution: str,
    aspect_ratio: str,
    duration: float,
    seed: int,
    guidance: float,
    temperature: float,
    steps: int,
    snr_shift: float,
    first_frame: torch.Tensor | None,
    progress_callback,
    interrupt_callback,
):
    if steps < 2:
        raise ValueError("GRN requires at least 2 refinement steps")
    args = copy(bundle.args)
    task = conditioning["task"]
    if task == "I2V" and first_frame is None:
        raise ValueError("I2V conditioning requires a first_frame IMAGE")
    if task != "I2V" and first_frame is not None:
        log.info("Ignoring first_frame because task is %s", task)

    pn = resolution.split(" ", 1)[0]
    ratio = parse_aspect_ratio_to_h_div_w(aspect_ratio)
    num_frames = 1 if task == "T2I" else min(
        args.video_frames, int(round(duration * args.video_fps)) + 1
    )
    dynamic, templates = get_dynamic_resolution_meta(
        args.dynamic_scale_schedule, args.train_h_div_w_list, args.video_frames
    )
    mapped_ratio = float(templates[np.argmin(np.abs(templates - ratio))])
    temporal_tokens = (num_frames - 1) // 4 + 1
    scale_schedule = dynamic[mapped_ratio][pn]["pt2scale_schedule"][temporal_tokens]

    args.mapped_h_div_w_template = mapped_ratio
    args.first_full_spatial_size_scale_index = (
        get_first_full_spatial_size_scale_index(scale_schedule)
    )
    args.tower_split_index = args.first_full_spatial_size_scale_index + 1
    args.max_infer_steps = int(steps)
    args.min_infer_steps = int(steps)
    args.complexity_aware_Tmax = int(steps)
    args.cfg_val = float(guidance)
    args.tau = float(temperature)
    args.snr_shift = float(snr_shift)
    args.seed = int(seed)
    args.progress_callback = progress_callback
    args.interrupt_callback = interrupt_callback

    model = bundle.streamed_model or bundle.transformer.model
    device = bundle.transformer.load_device
    dtype = model.head.norm.weight.dtype
    first_frame_labels = None
    if task == "I2V":
        _, ph, pw = scale_schedule[0]
        with _loaded(bundle.vae, dtype) as vae:
            first_frame_labels = model.encode_first_frame(vae, first_frame, ph * 16, pw * 16)

    _, _, get_visual_rope_embeds, _ = get_encode_decode_func(
        args.dynamic_scale_schedule
    )

    try:
        with _loaded(bundle.transformer, dtype):
            _, _, approx_signal = model.autoregressive_infer(
                scale_schedule=scale_schedule,
                label_B_or_BLT=[_move_condition(conditioning["positive"], device)],
                negative_label_B_or_BLT=_move_condition(conditioning["negative"], device),
                g_seed=int(seed),
                cfg_list=[float(guidance)],
                tau_list=[float(temperature)],
                gt_leak=args.gt_leak,
                args=args,
                get_visual_rope_embeds=get_visual_rope_embeds,
                noise_list=None,
                first_frame_condition=task == "I2V",
                first_frame_labels=first_frame_labels,
                chunk_offload_device=(
                    bundle.transformer.offload_device if bundle.streamed_model is not None else None
                ),
            )
    finally:
        for block in model.unregistered_blocks:
            block.attn.kv_caching(False)
        model.rope2d_freqs_grid = {
            key: value.cpu() for key, value in model.rope2d_freqs_grid.items()
        }

    del first_frame_labels
    with _loaded(bundle.vae, dtype) as vae:
        signal = approx_signal.to(next(vae.parameters()))
        images = torch.clamp((vae.decode(signal, slice=True) + 1) / 2, 0, 1)
        return images[0].permute(1, 2, 3, 0).float().cpu(), args.fps
