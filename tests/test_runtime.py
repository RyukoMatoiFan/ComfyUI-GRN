from __future__ import annotations

import os
import sys

import torch


ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime import _infer_architecture, default_args
from grn.schedules.dynamic_resolution import get_dynamic_resolution_meta


def fake_state(depth, chunks, embed, q_heads, kv_heads, intermediate):
    state = {}
    per_chunk = depth // chunks
    for index in range(depth):
        chunk, inner = divmod(index, per_chunk)
        prefix = f"block_chunks.{chunk}.module.{inner}"
        state[f"{prefix}.attn.q_proj.weight"] = torch.empty(
            (q_heads * 128, embed), device="meta"
        )
        state[f"{prefix}.attn.k_proj.weight"] = torch.empty(
            (kv_heads * 128, embed), device="meta"
        )
        state[f"{prefix}.mlp.up_proj.weight"] = torch.empty(
            (intermediate, embed), device="meta"
        )
    return state


def test_detects_grn_2b_layout():
    config = _infer_architecture(fake_state(28, 7, 2304, 18, 18, 8192))
    assert config["name"] == "GRN2b"
    assert config["depth"] == 28
    assert config["block_chunks"] == 7
    assert config["num_key_value_heads"] == 18


def test_detects_grn_8b_gqa_layout():
    config = _infer_architecture(fake_state(36, 6, 4096, 32, 8, 16384))
    assert config["name"] == "GRN8b"
    assert config["num_heads"] == 32
    assert config["num_key_value_heads"] == 8
    assert config["mlp_ratio"] == 4


def test_dynamic_resolution_has_supported_presets():
    args = default_args()
    resolutions, ratios = get_dynamic_resolution_meta(
        args.dynamic_scale_schedule, args.train_h_div_w_list, args.video_frames
    )
    assert 1.0 in resolutions
    assert "0.06M" in resolutions[1.0]
    assert "2M" in resolutions[1.0]
    assert 1.0 in ratios
    assert resolutions[1.0]["0.06M"]["pixel"] == (256, 256)
