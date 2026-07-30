"""Loading and inference orchestration for the ComfyUI GRN nodes."""

from __future__ import annotations

import contextlib
import logging
import os
import re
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
    del vae_payload, vae_state

    transformer_state = _load_state_dict(transformer_path)
    arch = _infer_architecture(transformer_state)
    if weight_dtype == "bfloat16":
        for key, value in transformer_state.items():
            if value.is_floating_point():
                transformer_state[key] = value.to(torch.bfloat16)
    elif weight_dtype != "float32":
        raise ValueError(f"Unsupported GRN weight dtype: {weight_dtype}")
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
        if lora_base_quantization == "int8":
            quantize_frozen_linears_int8(transformer)
        transformer.requires_grad_(False)

    text_wrapper = T5EncoderModel(
        text_len=512,
        dtype=torch.bfloat16,
        device=model_management.text_encoder_offload_device(),
        checkpoint_path=text_encoder_path,
        tokenizer_path=tokenizer_path,
        enable_fsdp=False,
    )

    return GRNBundle(
        transformer=_patcher(transformer),
        vae=_patcher(vae),
        text_encoder=_patcher(text_wrapper.model, text=True),
        text_wrapper=text_wrapper,
        args=args,
        architecture=arch["name"],
        lora_config=lora_config,
    )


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
    model_management.load_models_gpu([bundle.text_encoder])
    device = bundle.text_encoder.load_device
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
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
    args = bundle.args
    task = conditioning["task"]
    if task == "I2V" and first_frame is None:
        raise ValueError("I2V conditioning requires a first_frame IMAGE")
    if task != "I2V" and first_frame is not None:
        log.info("Ignoring first_frame because task is %s", task)

    pn = resolution.split(" ", 1)[0]
    ratio = float(aspect_ratio)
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
    args.cfg_val = float(guidance)
    args.tau = float(temperature)
    args.snr_shift = float(snr_shift)
    args.seed = int(seed)
    args.progress_callback = progress_callback
    args.interrupt_callback = interrupt_callback

    models_for_sampling = [bundle.transformer]
    if task == "I2V":
        models_for_sampling.append(bundle.vae)
    model_management.load_models_gpu(models_for_sampling)
    device = bundle.transformer.load_device
    positive = _move_condition(conditioning["positive"], device)
    negative = _move_condition(conditioning["negative"], device)
    _, _, get_visual_rope_embeds, _ = get_encode_decode_func(
        args.dynamic_scale_schedule
    )

    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    try:
        with torch.inference_mode(), autocast:
            _, _, approx_signal = bundle.transformer.model.autoregressive_infer(
                vae=bundle.vae.model,
                scale_schedule=scale_schedule,
                label_B_or_BLT=[positive],
                negative_label_B_or_BLT=negative,
                g_seed=int(seed),
                cfg_list=[float(guidance)],
                tau_list=[float(temperature)],
                gt_leak=args.gt_leak,
                args=args,
                get_visual_rope_embeds=get_visual_rope_embeds,
                noise_list=None,
                first_frame_condition=task == "I2V",
                first_frame_image=first_frame,
            )
        # GRN sampling and HBQ decoding have separate large activation peaks.
        # Stage them explicitly so transformer weights and cached allocator
        # segments do not reduce the memory available to the 3D VAE decoder.
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        model_management.load_models_gpu([bundle.vae])
        with torch.inference_mode(), autocast:
            images = torch.clamp(
                (bundle.vae.model.decode(approx_signal, slice=True) + 1) / 2,
                0,
                1,
            ).permute(0, 2, 3, 4, 1)
        return images[0].float().cpu(), args.fps
    finally:
        args.progress_callback = None
        args.interrupt_callback = None
        for block in bundle.transformer.model.unregistered_blocks:
            block.attn.kv_caching(False)
        bundle.transformer.model.rope2d_freqs_grid = {
            key: value.cpu()
            for key, value in bundle.transformer.model.rope2d_freqs_grid.items()
        }
