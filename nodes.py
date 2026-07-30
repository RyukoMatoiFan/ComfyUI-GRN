"""Native ComfyUI nodes for Generative Refinement Networks."""

from __future__ import annotations

import os
from fractions import Fraction

import folder_paths
import comfy.model_management
import comfy.utils
from comfy_api.latest import InputImpl, Types


GRN_MODELS_DIR = os.path.join(folder_paths.models_dir, "grn")
GRN_LORAS_DIR = os.path.join(GRN_MODELS_DIR, "loras")
folder_paths.folder_names_and_paths["grn"] = (
    [GRN_MODELS_DIR],
    {".pth", ".pt", ".ckpt", ".safetensors"},
)
folder_paths.folder_names_and_paths["grn_loras"] = (
    [GRN_LORAS_DIR],
    {".pth", ".pt", ".safetensors"},
)


def _all_grn_files():
    return folder_paths.get_filename_list("grn")


def _choices(predicate):
    choices = [name for name in _all_grn_files() if predicate(name)]
    return choices or [""]


def _transformers():
    return _choices(
        lambda name: os.path.splitext(name)[1].lower()
        in {".pth", ".pt", ".safetensors"}
        and "models_t5_" not in os.path.basename(name).lower()
        and "lora" not in os.path.basename(name).lower()
    )


def _vaes():
    return _choices(
        lambda name: os.path.splitext(name)[1].lower() == ".ckpt"
        or "tokenizer" in os.path.basename(name).lower()
    )


def _text_encoders():
    return _choices(
        lambda name: "models_t5_" in os.path.basename(name).lower()
        or "umt5" in os.path.basename(name).lower()
    )


def _loras():
    return ["none", *folder_paths.get_filename_list("grn_loras")]


def _resolve(folder, name):
    if not name:
        raise FileNotFoundError(
            f"No {folder} model was selected. Place the required files under "
            f"{GRN_MODELS_DIR} and refresh ComfyUI."
        )
    return folder_paths.get_full_path_or_raise(folder, name)


def _tokenizer_path(text_encoder_path):
    parent = os.path.dirname(text_encoder_path)
    nested = os.path.join(parent, "umt5-xxl")
    for candidate in (nested, parent):
        if os.path.isfile(os.path.join(candidate, "tokenizer_config.json")):
            return candidate
    raise FileNotFoundError(
        "Could not find the UMT5 tokenizer. Expected tokenizer_config.json in "
        f"{nested} (the layout used by the official GRN snapshot)."
    )


class GRNLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transformer": (
                    _transformers(),
                    {"tooltip": "GRN 2B or 8B transformer checkpoint."},
                ),
                "hbq_tokenizer": (
                    _vaes(),
                    {"tooltip": "HBQ image/video tokenizer checkpoint."},
                ),
                "umt5_encoder": (
                    _text_encoders(),
                    {
                        "tooltip": "models_t5_umt5-xxl-enc-bf16.pth. "
                        "Its tokenizer is discovered beside it."
                    },
                ),
                "weight_dtype": (
                    ["bfloat16", "float32"],
                    {
                        "tooltip": "bfloat16 is the recommended memory-efficient "
                        "inference format."
                    },
                ),
                "lora": (
                    _loras(),
                    {
                        "tooltip": "Optional GRN LoRA adapter from models/grn/loras."
                    },
                ),
                "lora_base_quantization": (
                    ["none", "int8"],
                    {
                        "tooltip": "INT8 stores frozen base Linear weights compactly. "
                        "It is only applied when a LoRA is selected."
                    },
                ),
            }
        }

    RETURN_TYPES = ("GRN_MODEL",)
    RETURN_NAMES = ("grn_model",)
    FUNCTION = "load"
    CATEGORY = "GRN"

    def load(
        self,
        transformer,
        hbq_tokenizer,
        umt5_encoder,
        weight_dtype="bfloat16",
        lora="none",
        lora_base_quantization="none",
    ):
        from .runtime import load_bundle

        transformer_path = _resolve("grn", transformer)
        vae_path = _resolve("grn", hbq_tokenizer)
        text_path = _resolve("grn", umt5_encoder)
        tokenizer_path = _tokenizer_path(text_path)
        lora_path = None if lora == "none" else _resolve("grn_loras", lora)
        return (
            load_bundle(
                transformer_path,
                vae_path,
                text_path,
                tokenizer_path,
                weight_dtype,
                lora_path,
                lora_base_quantization,
            ),
        )


class GRNTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "grn_model": ("GRN_MODEL",),
                "task": (["T2I", "T2V", "I2V"],),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "A cinematic scene with rich detail.",
                    },
                ),
                "negative_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "",
                    },
                ),
            }
        }

    RETURN_TYPES = ("GRN_CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"
    CATEGORY = "GRN"

    def encode(self, grn_model, task, prompt, negative_prompt):
        from .runtime import encode_prompts

        return (encode_prompts(grn_model, prompt, negative_prompt, task),)


class GRNDefaultNegativePrompt:
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("negative_prompt",)
    FUNCTION = "get"
    CATEGORY = "GRN"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def get(self):
        return (
            "ugly, blurry, low-resolution, low-detail, low-quality, noisy, "
            "artifacts, flickering, deformed, bad anatomy, bad hands, extra "
            "fingers, extra limbs, unnatural motion, text, watermark, logo",
        )


class GRNGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "grn_model": ("GRN_MODEL",),
                "conditioning": ("GRN_CONDITIONING",),
                "resolution": (
                    [
                        "0.06M (256px)",
                        "0.25M (512px)",
                        "0.41M (640px)",
                        "0.92M (960px)",
                        "1M (1024px)",
                        "2M (1440px)",
                    ],
                ),
                "aspect_ratio": (
                    [
                        "1.7777777778",
                        "1.5",
                        "1.3333333333",
                        "1.0",
                        "0.75",
                        "0.6666666667",
                        "0.5625",
                    ],
                    {"default": "1.0"},
                ),
                "duration": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 0.25,
                        "max": 5.0,
                        "step": 0.25,
                        "tooltip": "Video duration at 16 fps. Ignored for T2I.",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                    },
                ),
                "guidance": (
                    "FLOAT",
                    {"default": 3.0, "min": 1.0, "max": 10.0, "step": 0.1},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.1, "max": 3.0, "step": 0.05},
                ),
                "steps": (
                    "INT",
                    {"default": 50, "min": 2, "max": 100, "step": 1},
                ),
                "snr_shift": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05},
                ),
            },
            "optional": {
                "first_frame": (
                    "IMAGE",
                    {"tooltip": "Required when Text Encode task is I2V."},
                )
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "generate"
    CATEGORY = "GRN"

    def generate(
        self,
        grn_model,
        conditioning,
        resolution,
        aspect_ratio,
        duration,
        seed,
        guidance,
        temperature,
        steps,
        snr_shift,
        first_frame=None,
    ):
        from .runtime import generate

        progress = comfy.utils.ProgressBar(steps)
        images, fps = generate(
            grn_model,
            conditioning,
            resolution,
            aspect_ratio,
            duration,
            seed,
            guidance,
            temperature,
            steps,
            snr_shift,
            first_frame,
            progress.update_absolute,
            comfy.model_management.throw_exception_if_processing_interrupted,
        )
        return images, fps


class GRNGenerateVideo(GRNGenerate):
    """Run GRN video generation and return ComfyUI's native VIDEO type."""

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "generate_video"

    def generate_video(
        self,
        grn_model,
        conditioning,
        resolution,
        aspect_ratio,
        duration,
        seed,
        guidance,
        temperature,
        steps,
        snr_shift,
        first_frame=None,
    ):
        if conditioning["task"] == "T2I":
            raise ValueError(
                "GRN Generate Video requires T2V or I2V conditioning. "
                "Use GRN Autoregressive Generate for T2I."
            )
        images, fps = super().generate(
            grn_model,
            conditioning,
            resolution,
            aspect_ratio,
            duration,
            seed,
            guidance,
            temperature,
            steps,
            snr_shift,
            first_frame,
        )
        video = InputImpl.VideoFromComponents(
            Types.VideoComponents(
                images=images,
                audio=None,
                frame_rate=Fraction(fps),
            )
        )
        return (video,)


NODE_CLASS_MAPPINGS = {
    "GRNLoader": GRNLoader,
    "GRNTextEncode": GRNTextEncode,
    "GRNDefaultNegativePrompt": GRNDefaultNegativePrompt,
    "GRNGenerate": GRNGenerate,
    "GRNGenerateVideo": GRNGenerateVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GRNLoader": "GRN Loader",
    "GRNTextEncode": "GRN Text Encode",
    "GRNDefaultNegativePrompt": "GRN Default Negative Prompt",
    "GRNGenerate": "GRN Autoregressive Generate",
    "GRNGenerateVideo": "GRN Autoregressive Generate Video",
}
