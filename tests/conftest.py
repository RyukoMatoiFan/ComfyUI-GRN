"""Offline ComfyUI interfaces for the custom nodes."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)


def module(name, **attrs):
    stub = ModuleType(name)
    vars(stub).update(attrs)
    sys.modules[name] = stub
    return stub


class ModelPatcher:
    def __init__(self, model, load_device, offload_device):
        self.model = model
        self.load_device = load_device
        self.offload_device = offload_device

    def detach(self):
        self.model.to(self.offload_device)


def load_models_gpu(patchers, *, force_full_load):
    assert force_full_load
    for patcher in patchers:
        patcher.model.to(patcher.load_device)


def cpu():
    return torch.device("cpu")


files = [
    "GRN_T2V_TITAN_FSA_sft10600_ema.pth",
    "HBQ_image_video_tokenizer_64dim_M4_20260626.ckpt",
    "umt5-xxl/models_t5_umt5-xxl-enc-bf16.pth",
]
module(
    "folder_paths", models_dir="models", folder_names_and_paths={},
    get_filename_list=lambda name: files if name == "grn" else [],
    get_full_path_or_raise=lambda folder, name: name,
)
module(
    "comfy",
    model_management=module(
        "comfy.model_management", get_torch_device=cpu,
        unet_offload_device=cpu, text_encoder_offload_device=cpu,
        load_models_gpu=load_models_gpu,
        throw_exception_if_processing_interrupted=lambda: None,
    ),
    model_patcher=module("comfy.model_patcher", ModelPatcher=ModelPatcher),
    utils=module(
        "comfy.utils", load_torch_file=torch.load,
        ProgressBar=lambda steps: SimpleNamespace(update_absolute=lambda step, total: None),
    ),
)
module("comfy_api", latest=module(
    "comfy_api.latest",
    InputImpl=SimpleNamespace(VideoFromComponents=lambda components: components),
    Types=SimpleNamespace(VideoComponents=SimpleNamespace),
))

# Provide a package name even when the checkout directory contains a hyphen.
spec = importlib.util.spec_from_file_location("comfy_grn", ROOT / "__init__.py")
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
sys.modules["__init__"] = package
spec.loader.exec_module(package)
