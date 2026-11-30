# SPDX-License-Identifier: Apache-2.0
"""Helios 14B: finding Helios's modules, the settings both pipelines share, and loading a transformer."""
import importlib
import sys

import torch


def _helios(name):
    """Helios's module `name` (e.g. "modules.helios_kernels"): from a `helios` package the host process has already
    imported, otherwise the vendored copy."""
    root = "helios" if "helios" in sys.modules else "stridear._vendor.helios.helios"
    return importlib.import_module(f"{root}.{name}")


NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, "
    "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn "
    "faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in "
    "the background, walking backwards")
HEIGHT, WIDTH = 384, 640
FRAMES_PER_CHUNK = 33
DRAFT = dict(pyramid_num_stages=3, pyramid_num_inference_steps_list=[2, 2, 2])


def _transformer(path):
    HeliosTransformer3DModel = _helios("diffusers_version.transformer_helios_diffusers").HeliosTransformer3DModel
    kernels = _helios("modules.helios_kernels")
    replace_all_norms_with_flash_norms = kernels.replace_all_norms_with_flash_norms
    replace_rmsnorm_with_fp32 = kernels.replace_rmsnorm_with_fp32
    tr = HeliosTransformer3DModel.from_pretrained(path, subfolder="transformer", torch_dtype=torch.bfloat16)
    tr = replace_rmsnorm_with_fp32(tr)
    tr = replace_all_norms_with_flash_norms(tr)
    try:
        tr.set_attention_backend("_flash_3_hub")
    except Exception:
        tr.set_attention_backend("flash_hub")
        print("FlashAttention 3 unavailable, using FlashAttention 2: outputs will not match the reference latents")
    return tr
