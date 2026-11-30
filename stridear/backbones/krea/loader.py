# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Adapted from Krea Realtime (https://github.com/krea-ai/realtime-video, CC BY-NC-SA 4.0): the generation loop,
# KV-cache layout and loaders follow Krea's session code so that StrideAR outputs match it bit for bit.
"""Krea Realtime 14B and its Self-Forcing 1.3B drafter: finding Krea's modules, the attention kernel, and loading the
models (Krea's loaders)."""
import importlib
import os
import sys
from pathlib import Path

import torch

# Inside Krea's own server its modules (wan, utils, v2v) are already imported: use those, not the vendored copy.
_HOST = "wan" in sys.modules
_ROOT = "" if _HOST else "stridear._vendor.krea."


def _krea(name):
    """Krea's module `name` (e.g. "utils.wan_wrapper"): the host's in host mode, otherwise the vendored copy."""
    return importlib.import_module(_ROOT + name)


os.environ.setdefault("DISABLE_SAGEATTENTION", "1")   # SageAttention changes numerics


def _set_model_folder(weights):
    """Krea's code reads MODEL_FOLDER from the environment once, when its `settings` module is first imported, and
    other modules copy the value from there. Loading again from another folder has to update those copies too, or the
    text encoder, tokenizer and model configs are still read from the first folder. A host's own modules are left
    alone, as before."""
    os.environ["MODEL_FOLDER"] = weights
    if _HOST:
        return
    for mod_name, mod in list(sys.modules.items()):
        if mod_name.startswith(_ROOT) and "MODEL_FOLDER" in vars(mod):
            mod.MODEL_FOLDER = weights


def _install_attention(backend=None):
    """Route every attention call in the vendored Krea/Wan code through stridear.attention, which picks the kernel for
    this GPU (FlashAttention 3 on Hopper, 4 on Blackwell; see attention.py). Call after MODEL_FOLDER is set."""
    from ... import attention as A
    name = A.select(backend)
    _krea("wan.modules.attention")
    wan = _ROOT + "wan"
    patched = []
    for mod_name, mod in list(sys.modules.items()):
        if mod_name == wan or mod_name.startswith(wan + "."):
            if hasattr(mod, "flash_attention"):
                mod.flash_attention = A.flash_attention
                patched.append(mod_name)
            for flag in ("FLASH_ATTN_2_AVAILABLE", "FLASH_ATTN_3_AVAILABLE"):
                if hasattr(mod, flag):
                    setattr(mod, flag, True)
    if not _HOST and wan + ".modules.attention" not in patched:
        raise RuntimeError(f"no attention module under {wan} was patched; Krea would run its own attention kernel")
    _install_attention.patched = patched
    return name


DEV = "cuda"
FRAME_SEQ_LENGTH = 1560          # tokens per latent frame at 832x480 (Krea pipeline constant)
NUM_FRAME_PER_BLOCK = 3
CROSSATTN_LEN = 512
TARGET_CKPT = "krea-realtime-video-14b.safetensors"
DRAFTER_CKPT = "self_forcing_dmd.pt"


def _install_config_only_loader():
    """The 14B weights come from Krea's state dict, so Wan2.1-T2V-14B/ holds only config.json: build from config."""
    CausalWanModel = _krea("wan.modules.causal_model").CausalWanModel
    if getattr(CausalWanModel, "_stridear_config_only", False):
        return
    orig = CausalWanModel.from_pretrained.__func__

    def from_pretrained(cls, path, **kw):
        if any(f.startswith("diffusion_pytorch_model") for f in os.listdir(path)):
            return orig(cls, path, **kw)
        return cls.from_config(cls.load_config(path), **kw)

    CausalWanModel.from_pretrained = classmethod(from_pretrained)
    CausalWanModel._stridear_config_only = True


# ---------------------------------------------------------------- model loading (Krea's loaders)
def load_state_dict_auto(checkpoint_path):
    from safetensors.torch import load_file
    p = str(checkpoint_path)
    suffix = Path(p).suffix.lower()
    if suffix in {".safetensors", ".sft"}:
        return load_file(p, device="cpu")
    obj = torch.load(p, map_location="cpu")
    if isinstance(obj, dict) and any(k.startswith("model.") or k.startswith("module.") for k in obj):
        return obj
    if isinstance(obj, dict):
        for key in ("state_dict", "model", "model_state_dict", "generator", "generator_ema", "net"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    raise RuntimeError(f"unrecognised checkpoint structure in {p}")


class _skip_init:
    """Building a Wan model fills it with random weights (108 s for 14B on an H100 pod) that the checkpoint then
    replaces; inside this block the torch.nn.init fillers do nothing."""
    NAMES = ("uniform_", "normal_", "trunc_normal_", "constant_", "ones_", "zeros_", "xavier_uniform_", "xavier_normal_",
             "kaiming_uniform_", "kaiming_normal_", "orthogonal_")

    def __enter__(self):
        self.saved = {n: getattr(torch.nn.init, n) for n in self.NAMES}
        for n in self.NAMES:
            setattr(torch.nn.init, n, lambda tensor, *a, **k: tensor)

    def __exit__(self, *exc):
        for n, f in self.saved.items():
            setattr(torch.nn.init, n, f)


def load_wan_wrapper(checkpoint_path, timestep_shift=5.0, device=None):
    """`device`: where the weights are left (default: the GPU). With "cpu" the model never occupies GPU memory while
    loading; the caller moves it to the GPU before calling it."""
    device = DEV if device is None else device
    WanDiffusionWrapper = _krea("utils.wan_wrapper").WanDiffusionWrapper
    sd = load_state_dict_auto(checkpoint_path)
    k0 = sd["model.blocks.0.self_attn.k.weight"]
    model_name = "Wan2.1-T2V-1.3B" if k0.shape[0] == 1536 else "Wan2.1-T2V-14B"
    with _skip_init():
        w = WanDiffusionWrapper(model_name=model_name, timestep_shift=timestep_shift, is_causal=True)
    # the checkpoint's tensors become the parameters, go to the GPU as stored, and are cast there: the same bf16
    # values as casting on the CPU, without a second copy in RAM
    w.load_state_dict(sd, assign=True)
    w.eval()
    w.requires_grad_(False)
    w.to(device)
    w = w.to(dtype=torch.bfloat16)
    for block in w.model.blocks:
        block.self_attn.fuse_projections()
    return w


def cached_prompt_embeds(prompt):
    """The built-in example prompts ship with their text-encoder output (the rows before the zero padding), so they
    run without the 11 GB text encoder. Returns None for any other prompt."""
    import hashlib
    from safetensors import safe_open
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_embeds_krea.safetensors")
    key = hashlib.sha256(prompt.encode()).hexdigest()
    if not os.path.exists(path):
        return None
    with safe_open(path, "pt") as f:
        if key not in f.keys():
            return None
        rows = f.get_tensor(key)
    out = torch.zeros(1, CROSSATTN_LEN, rows.shape[1], dtype=rows.dtype, device=DEV)
    out[0, :rows.shape[0]] = rows.to(DEV)
    return {"prompt_embeds": out}


def load_text_encoder(device=None):
    """`device`: where the weights are left (default: the GPU). Krea's code builds the encoder on the GPU, so with
    "cpu" it is loaded there first and then moved to RAM; the caller moves it back to the GPU to encode."""
    from stridear.weights import fetch_text_encoder
    fetch_text_encoder(os.environ["MODEL_FOLDER"])
    WanTextEncoder = _krea("utils.wan_wrapper").WanTextEncoder
    te = WanTextEncoder()
    te.eval()
    te.to(dtype=torch.bfloat16)
    te.requires_grad_(False)
    te.to(DEV)
    if device is not None and torch.device(device) != torch.device(DEV):
        te.to(device)
        torch.cuda.empty_cache()
    return te


def load_vae():
    vae_block3 = _krea("demo_utils.vae_block3")
    VAEEncoderWrapper, VAEDecoderWrapper = vae_block3.VAEEncoderWrapper, vae_block3.VAEDecoderWrapper
    WanVAE = _krea("wan.modules.vae").WanVAE
    vae_path = os.path.join(os.environ["MODEL_FOLDER"], "Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth")
    vae = WanVAE(vae_pth=vae_path, dtype=torch.float16, device=DEV)
    vae_encoder = VAEEncoderWrapper(vae)
    vae_decoder = VAEDecoderWrapper()
    sd = torch.load(vae_path, map_location="cpu")
    vae_decoder.load_state_dict({k: v for k, v in sd.items() if "decoder." in k or "conv2" in k}, strict=False)
    for m in (vae_encoder, vae_decoder):
        m.eval()
        m.to(dtype=torch.float16)
        m.requires_grad_(False)
        m.to(DEV)
    return vae_encoder, vae_decoder


class Models:
    """Loads the target, drafter, text encoder and VAE from one weights directory (see `stridear download`).

    For hosts that manage GPU memory themselves (the ComfyUI node's low-VRAM mode):
      transformer_device="cpu"    the target and drafter are loaded into RAM and never occupy GPU memory while loading
      text_encoder_device="cpu"   the text encoder is in RAM, not on the GPU, by the time the transformers load
    A model left in RAM must be on the GPU while it runs; moving it there and back is the host's job. The weights are
    the same either way, so the outputs are too.
    """

    def __init__(self, weights, timestep_shift=5.0, attention=None, text_encoder=True, transformer_device="cuda",
                 text_encoder_device="cuda"):
        weights = os.path.abspath(weights)
        _set_model_folder(weights)                    # read by the vendored Krea code
        self.attention = _install_attention(attention)
        _install_config_only_loader()
        # text_encoder=False: the caller passes prompt embeddings
        self.text_encoder = load_text_encoder(text_encoder_device) if text_encoder else None
        self.vae_encoder, self.vae_decoder = load_vae()
        self.target = load_wan_wrapper(os.path.join(weights, TARGET_CKPT), timestep_shift, transformer_device)
        self.drafter = load_wan_wrapper(os.path.join(weights, DRAFTER_CKPT), timestep_shift, transformer_device)

    def encode_prompts(self, prompts):
        """Prompt embeddings computed once (same numbers as computing them inside the session)."""
        return {p: {k: v.clone() for k, v in self.text_encoder(text_prompts=[p]).items()} for p in prompts}
