# SPDX-License-Identifier: Apache-2.0
"""LongLive-2.0 5B: finding LongLive's modules, the attention kernel, and loading the pipeline and the drafter."""
import contextlib
import importlib
import os
import sys

import torch

_PACKAGE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # stridear/
_VENDOR = os.path.join(_PACKAGE, "_vendor", "longlive")
# Inside LongLive's own repository its modules (pipeline, utils, wan_5b) are already importable: use those.
_HOST = "wan_5b" in sys.modules
_ROOT = "" if _HOST else "stridear._vendor.longlive."


def _longlive(name):
    """LongLive's module `name` (e.g. "utils.config"): the host's in host mode, otherwise the vendored copy."""
    return importlib.import_module(_ROOT + name)


FPS = 24
NUM_FRAME_PER_BLOCK = 8
TARGET_CKPT = os.path.join("LongLive-2.0-5B", "model_bf16.pt")
DRAFTER_CKPT = os.path.join("LongLive-2.0-5B-S2", "model_te.pt")
WAN_DIR = os.path.join("wan_models", "Wan2.2-TI2V-5B")     # the path LongLive's loaders use, relative to the weights dir
TARGET_STEPS, DRAFTER_STEPS = 4, 2


def frames_for_blocks(blocks):
    return (NUM_FRAME_PER_BLOCK * blocks - 1) * 4 + 1


def _install_attention(backend=None):
    """LongLive's attention module picks FlashAttention 2 unless told otherwise. On Hopper, give it FlashAttention 3
    from the Hugging Face kernel hub under the module name it imports (`flash_attn_interface`); on Blackwell its own
    FlashAttention 4 path (`flash_attn.cute`). Returns the kernel name."""
    from ... import attention as A
    name = A.select(backend)
    attention = _ROOT + "wan_5b.modules.attention"
    if name == "fa3":
        if "flash_attn_interface" not in sys.modules:
            try:
                import flash_attn_interface  # noqa: F401  (a source build of FlashAttention 3)
            except ImportError:
                from kernels import get_kernel
                sys.modules["flash_attn_interface"] = get_kernel("kernels-community/flash-attn3")
        os.environ["LLV2_USE_FA3"] = "1"
        os.environ.pop("LLV2_USE_FA4", None)
        m = sys.modules.get(attention)
        if m is not None:            # already imported (inside LongLive's own scripts): patch its module globals
            m.flash_attn_interface = sys.modules["flash_attn_interface"]
            m.FLASH_ATTN_3_AVAILABLE = True
            m._USE_FA3 = True
    elif name == "fa4":
        os.environ["LLV2_USE_FA4"] = "1"
        os.environ.pop("LLV2_USE_FA3", None)
        m = sys.modules.get(attention)
        if m is not None:
            m._USE_FA4, m._USE_FA3 = True, False
    else:
        os.environ.pop("LLV2_USE_FA3", None)
        os.environ.pop("LLV2_USE_FA4", None)
    if not _HOST:
        _check_attention(_longlive("wan_5b.modules.attention"), name)
    return name


def _check_attention(m, name):
    """The vendored attention module reads its kernel choice from the environment when it is first imported and from
    its module globals afterwards. Fail here if it did not take the kernel `name`, instead of running another one."""
    want = {"fa3": (True, False), "fa4": (False, True)}.get(name, (False, False))
    got = (m._USE_FA3, m._USE_FA4)
    installed = {"fa3": m.FLASH_ATTN_3_AVAILABLE, "fa4": m.FLASH_ATTN_4_AVAILABLE, "fa2": m.FLASH_ATTN_2_AVAILABLE}[name]
    if got != want or not installed:
        raise RuntimeError(f"{m.__name__} did not take attention kernel {name!r}: _USE_FA3, _USE_FA4 = {got}, "
                           f"its import of that kernel {'succeeded' if installed else 'failed'}")
    _install_attention.checked = m.__name__


@contextlib.contextmanager
def _in_dir(path):
    """LongLive's loaders read `wan_models/Wan2.2-TI2V-5B/...` relative to the working directory."""
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class Models:
    """Loads LongLive's pipeline (target generator, T5, VAE) and the 2-step drafter from `weights`
    (see `stridear download --backbone longlive`)."""

    def __init__(self, weights, attention=None):
        from omegaconf import OmegaConf
        self.weights = os.path.abspath(weights)
        for p in (TARGET_CKPT, DRAFTER_CKPT, os.path.join(WAN_DIR, "Wan2.2_VAE.pth")):
            if not os.path.exists(os.path.join(self.weights, p)):
                raise FileNotFoundError(f"{p} not found in {self.weights}; run: stridear download --backbone longlive")
        self.attention = _install_attention(attention)
        CausalDiffusionInferencePipeline = _longlive("pipeline").CausalDiffusionInferencePipeline
        normalize_config = _longlive("utils.config").normalize_config
        load_generator_checkpoint = _longlive("utils.inference_utils").load_generator_checkpoint
        WanDiffusionWrapper = _longlive("utils.wan_5b_wrapper").WanDiffusionWrapper
        torch.set_grad_enabled(False)
        config = normalize_config(OmegaConf.load(os.path.join(_VENDOR, "configs", "inference.yaml")))
        config.inference.streaming_vae = False
        config.inference.vae_device = None
        config.inference.sampling_steps = TARGET_STEPS
        self.config = normalize_config(config)
        self.device = torch.device("cuda")
        with _in_dir(self.weights):
            self.pipe = CausalDiffusionInferencePipeline(self.config, device=self.device)
            load_generator_checkpoint(self.pipe.generator, os.path.join(self.weights, TARGET_CKPT))
            self.pipe = self.pipe.to(device=self.device, dtype=torch.bfloat16)
            self.pipe.generator.model.eval().requires_grad_(False)
            self.drafter = WanDiffusionWrapper(**self.config.model_kwargs, is_causal=True)
            load_generator_checkpoint(self.drafter, os.path.join(self.weights, DRAFTER_CKPT))
            self.drafter = self.drafter.to(device=self.device, dtype=torch.bfloat16)
            self.drafter.model.eval().requires_grad_(False)
        self.target = self.pipe.generator
