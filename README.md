# ComfyUI-GRN

Native ComfyUI nodes for ByteDance's Generative Refinement Networks (GRN).
The integration runs GRN's autoregressive refinement loop directly and supports
text-to-image, text-to-video, and image-to-video generation.

GRN is not a diffusion model, so it does not use ComfyUI's `KSampler`. The
**GRN Autoregressive Generate** node owns the model's discrete refinement
schedule. T2I uses the standard ComfyUI `IMAGE` output, while **GRN
Autoregressive Generate Video** returns ComfyUI's native `VIDEO` type with the
frame rate embedded in it.

## Nodes

| Node | Purpose |
|---|---|
| **GRN Loader** | Loads a GRN 2B/8B transformer, HBQ tokenizer, UMT5 encoder, and optional LoRA. The transformer architecture is detected from its weights. |
| **GRN Text Encode** | Encodes positive and negative prompts and selects T2I, T2V, or I2V. Task tokens are added automatically. |
| **GRN Default Negative Prompt** | Provides the upstream-style quality negative prompt. |
| **GRN Autoregressive Generate** | Runs T2I refinement and returns a standard ComfyUI image. |
| **GRN Autoregressive Generate Video** | Runs T2V/I2V refinement and returns native ComfyUI video, ready for `Save Video`. |

## Installation

Install the Python dependencies in ComfyUI's Python environment:

```bash
pip install -r custom_nodes/ComfyUI-GRN/requirements.txt
```

FlashAttention-4 is optional. When it is unavailable, including on Windows, the
node uses PyTorch scaled-dot-product attention and evaluates the CFG branches
independently.

Download the official files from
[`bytedance-research/GRN`](https://huggingface.co/bytedance-research/GRN) and
place them under `ComfyUI/models/grn`. Nested Hugging Face snapshot layouts are
supported. A typical unified 8B installation is:

```text
ComfyUI/models/grn/
├── GRN_T2V_TITAN_FSA_sft10600_ema.pth
├── HBQ_image_video_tokenizer_64dim_M4_20260626.ckpt
└── umt5-xxl/
    ├── models_t5_umt5-xxl-enc-bf16.pth
    └── umt5-xxl/
        ├── tokenizer.json
        ├── tokenizer_config.json
        └── special_tokens_map.json
```

Put optional GRN LoRA adapters in `ComfyUI/models/grn/loras`.

Restart ComfyUI after installing dependencies. Select each file in **GRN
Loader**. `bfloat16` is recommended for the transformer; `float32` is provided
for fidelity and debugging when memory permits.

## Workflows

Example workflows are in [`example_workflows`](example_workflows):

- `grn_t2i.json`
- `grn_t2v.json`
- `grn_i2v.json`

For video, connect the `video` output of **GRN Autoregressive Generate Video**
directly to ComfyUI's **Save Video** node. No frame-batch conversion node or
separate fps connection is required (the released models use 16 fps).

Choose an aspect ratio by **width:height**, for example `16:9 (landscape)`,
`1:1 (square)` or `9:16 (portrait)`. Saved numeric values still use GRN's
height/width convention, so `0.5625` means landscape. GRN selects the nearest
available template. Native video output requires a ComfyUI build with
`comfy_api.latest`.

Resolution is selected by the training pixel budget. The displayed square size
is approximate for non-square aspect ratios:

| Preset | Square output |
|---|---:|
| `0.06M` | 256×256 |
| `0.25M` | 512×512 |
| `0.41M` | 640×640 |
| `0.92M` | 960×960 |
| `1M` | 1024×1024 |
| `2M` | 1440×1440 |

T2V and I2V durations are quantized to the tokenizer's temporal stride and are
capped at 81 frames (5 seconds at 16 fps). I2V center-crops and resizes the
connected ComfyUI image in memory; no temporary image or video files are used.

## Memory notes

Start with `bfloat16`, `0.06M` and a short duration. The loader applies
`weight_dtype` to both the transformer and UMT5.

- Set `lora_base_quantization` to `int8` to store frozen transformer linear
  weights in INT8, even with `lora` set to `none`. Each layer converts its
  weights back to the compute dtype during inference. This saves weight
  memory and can change output slightly.
- Enable `low_vram` to transfer one transformer block chunk at a time and
  offload it after use. This trades speed for lower peak memory. Savings
  depend on the checkpoint's chunk count. The default loads the full
  transformer for sampling, including under ComfyUI's `--lowvram` setting.

GRN offloads UMT5 after prompt encoding. I2V encodes the first frame and
offloads HBQ before sampling. The transformer is released before HBQ decodes
the result. Resolution and duration still affect activation memory.

## Offline tests

With PyTorch and the runtime dependencies installed, install `pytest>=7.0`
and run `python -m pytest -q` from the repository root. Tests use synthetic
CPU weights and local ComfyUI stubs and require no model downloads.

## License and provenance

The inference implementation is adapted from
[`bytedance/GRN`](https://github.com/bytedance/GRN) at source commit
`a600186b31adeb798da9e3637af73377195b8556`. The vendored inference files retain
the upstream MIT license in [`LICENSE`](LICENSE). Training, datasets,
evaluation, Gradio, distributed execution, and file-based video writing are not
included.
