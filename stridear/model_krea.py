# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Adapted from Krea Realtime (https://github.com/krea-ai/realtime-video, CC BY-NC-SA 4.0): the generation loop,
# KV-cache layout and loaders follow Krea's session code so that StrideAR outputs match it bit for bit.
"""StrideAR decoder for Krea Realtime 14B (target) with the Self-Forcing 1.3B model as drafter.

Per block b of H blocks (3 latent frames each, 5 denoising steps by default):
  1. rebuild the drafter's context KV cache from the committed latents (the target's only on target blocks)
  2. draw the block's step noises from the session RNG, always, so the RNG stream does not depend on the schedule
  3. target block (b in the schedule): the 14B target denoises it; otherwise the 1.3B drafter does
  4. commit the latents, VAE-decode, emit frames
"""
import importlib
import os
import sys
import time
from collections import deque
from pathlib import Path

import torch

from . import engine as _engine
from .block import Block
from .schedule import uniform_k
from .video import FPS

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
    from . import attention as A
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


# ---------------------------------------------------------------- KV caches (shapes exactly as Krea's pipeline allocates them)
def _kv_cache(model_wrapper, n_tokens, device, dtype=torch.bfloat16):
    cfg = model_wrapper.model.config
    shape = [1, n_tokens, cfg.num_heads, cfg.dim // cfg.num_heads]
    return [{"k": torch.zeros(shape, dtype=dtype, device=device).contiguous(),
             "v": torch.zeros(shape, dtype=dtype, device=device).contiguous(),
             "global_end_index": 0, "local_end_index": 0} for _ in model_wrapper.model.blocks]


def _crossattn_cache(model_wrapper, device, dtype=torch.bfloat16):
    cfg = model_wrapper.model.config
    shape = [1, CROSSATTN_LEN, cfg.num_heads, cfg.dim // cfg.num_heads]
    return [{"k": torch.zeros(shape, dtype=dtype, device=device).contiguous(),
             "v": torch.zeros(shape, dtype=dtype, device=device).contiguous(),
             "is_init": False} for _ in model_wrapper.model.blocks]


def _zero_kv(cache):
    for c in cache:
        c["k"].zero_(); c["v"].zero_(); c["global_end_index"] = 0; c["local_end_index"] = 0


# ---------------------------------------------------------------- the session
class StrideARSession:
    def __init__(self, models, prompt, seed, num_blocks, anchors, prompt_embeds=None, width=832, height=480,
                 kv_cache_num_frames=3, num_denoising_steps=5, timestep_shift=5.0, strength=1.0,
                 keep_first_frame=False, lazy_target_kv=True, skip_draft_on_anchors=True, frame_callback=None,
                 start_image=None, input_video=None):
        FlowMatchScheduler = _krea("utils.scheduler").FlowMatchScheduler
        get_denoising_schedule = _krea("v2v").get_denoising_schedule
        self.models = models
        self.prompt = prompt
        self.num_blocks = num_blocks
        if input_video is None:
            strength = 1.0            # as Krea: strength below 1 only means something with an input video
        self.kv_cache_num_frames = kv_cache_num_frames
        self.keep_first_frame = keep_first_frame
        self.lazy_target_kv = lazy_target_kv
        self.skip_draft_on_anchors = skip_draft_on_anchors
        self.frame_callback = frame_callback or (lambda *a: None)
        self.gpu = torch.cuda.current_device()
        self.width, self.height = width // 8 * 8, height // 8 * 8
        self.latent_width, self.latent_height = self.width // 8, self.height // 8
        self.nfpb = NUM_FRAME_PER_BLOCK
        self.block_idx = 0
        self.current_start_frame = 0
        self.frame_context_cache = deque(maxlen=1 + (kv_cache_num_frames - 1) * 4)
        self.encode_vae_cache = [None] * 55
        self.decode_vae_cache = [None] * 55
        self.counts = {}          # block -> forward counts {"D_ctx","D","T_ctx","T"}
        self.block_times = {}     # block -> seconds (cuda-synced)
        # RNG and noise: identical draw order to Krea's session (noise tensor first, then per-block step noises)
        self.rnd = torch.Generator(self.gpu).manual_seed(seed)
        # image-to-video: the start image takes the first block of latent frames, the video follows it
        self.has_start_image = start_image is not None
        latent_shape = [1, (num_blocks + self.has_start_image) * self.nfpb, 16, self.latent_height, self.latent_width]
        self.all_latents = torch.zeros(latent_shape, device=self.gpu, dtype=torch.bfloat16).contiguous()
        self.noise = torch.randn(latent_shape, device=self.gpu, dtype=torch.bfloat16, generator=self.rnd).contiguous()
        # attention window and caches, as init_models does
        attn_size = kv_cache_num_frames + self.nfpb
        for block in models.target.model.blocks:
            block.self_attn.local_attn_size = -1
        self.local_attn_size = attn_size
        n_tokens = attn_size * FRAME_SEQ_LENGTH
        self.target_kv = _kv_cache(models.target, n_tokens, self.gpu)
        self.target_ca = _crossattn_cache(models.target, self.gpu)
        self.drafter_kv = _kv_cache(models.drafter, n_tokens, self.gpu)
        self.drafter_ca = _crossattn_cache(models.drafter, self.gpu)
        models.target.model.block_mask = None
        # scheduler and denoising schedule (strength 1.0 -> [1000, 937.5, 833.3, 625, 0] for 5 steps)
        self.scheduler = FlowMatchScheduler(shift=timestep_shift, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        st = self.scheduler.timesteps
        zero_padded = torch.cat((st.cpu(), torch.tensor([0], dtype=torch.float32))).to(self.gpu)
        self.denoising_step_list = get_denoising_schedule(zero_padded, strength, steps=num_denoising_steps)
        if input_video is not None:
            self._noise_from_video(input_video)
        # `anchors` is a list of target blocks, or a function of the final block count (a short input video caps it)
        self.anchors = set(anchors(self.num_blocks) if callable(anchors) else anchors)
        # prompt conditioning (bf16, contiguous), computed here or passed in from a one-time encode
        cond = prompt_embeds if prompt_embeds is not None else models.text_encoder(text_prompts=[prompt])
        self.conditional_dict = {k: v.to(dtype=torch.bfloat16).contiguous() for k, v in cond.items()}
        self.current_prompt_embeds = self.conditional_dict["prompt_embeds"]
        self.prev_prompt_embeds = self.current_prompt_embeds      # what the previous block was conditioned on
        self._ca_prompt = {"T": None, "D": None}                  # the embeddings each cross-attention cache holds
        self.last_pred = None
        self.start_latents = self._encode_start_image(start_image) if self.has_start_image else None

    def set_prompt_embeds(self, embeds):
        """Condition the following blocks on new prompt embeddings; call between blocks. As in Krea, a block's
        context forward still uses the previous block's prompt and its denoising steps use the new one."""
        self.current_prompt_embeds = embeds

    def _condition(self, key, cache, embeds):
        """A model's cross-attention cache holds the keys and values of one prompt. Rebuild it when this forward
        needs another prompt, so neither model ever attends to a stale one (the target may have skipped blocks)."""
        if self._ca_prompt[key] is not embeds:
            for c in cache:
                c["is_init"] = False
            self._ca_prompt[key] = embeds

    def _noise_from_video(self, path):
        """Krea's video-to-video start: the input video's latents, noised to the first denoising step, replace the
        pure noise each block starts from. The video's length caps the number of blocks."""
        encode_video_latent = _krea("v2v").encode_video_latent
        s = self.denoising_step_list[0] / 1000
        latents, _ = encode_video_latent(self.models.vae_encoder, encode_vae_cache=[None] * 55, video_path_or_url=path,
                                         height=self.height, width=self.width, stream=False, max_frames=None,
                                         resample_to=None)
        latents = latents[None].to(self.gpu, dtype=self.noise.dtype).movedim(1, 2)
        self.noise = (latents * (1.0 - s) + torch.randn(latents.shape, device=self.noise.device, dtype=self.noise.dtype,
                                                       generator=self.rnd) * s).contiguous()
        self.num_blocks = min(latents.shape[1] // self.nfpb - 1, self.num_blocks)

    def _encode_start_image(self, image):
        """Krea's setup_start_frame: the image (PIL, RGB, any size; resized to the video size) repeated over one
        context window and VAE-encoded to nfpb latent frames."""
        import torchvision.transforms.functional as TF
        encode_video_latent = _krea("v2v").encode_video_latent
        n = 1 + (self.kv_cache_num_frames - 1) * 4
        t = TF.to_tensor(image).to(dtype=torch.float16).to(DEV).sub_(0.5).mul_(2.0)
        return encode_video_latent(self.models.vae_encoder, [None] * 55, resample_to=16, max_frames=81,
                                   video_path_or_url=None, frames=torch.stack([t] * n), height=480, width=832,
                                   stream=False)[0].transpose(0, 1)[None]

    # ---- context ------------------------------------------------------------------------------------------
    def _clean_context_frames(self):
        encode_video_latent = _krea("v2v").encode_video_latent
        n = self.kv_cache_num_frames
        clean = self.all_latents[:, :self.current_start_frame]
        if self.keep_first_frame or (self.block_idx - 1) * self.nfpb < n:
            if n == 1:
                return clean[:, :1]
            return torch.cat((clean[:, :1], clean[:, 1:][:, -n + 1:]), dim=1)
        clean = clean[:, 1:][:, -n + 1:]
        frame_for_vae = self.frame_context_cache[0][0].half().to(DEV)
        first = encode_video_latent(self.models.vae_encoder, [None] * 55, resample_to=16, max_frames=81,
                                    video_path_or_url=None, frames=frame_for_vae, height=480, width=832,
                                    stream=False)[0].transpose(0, 1)[None]
        return torch.cat((first.to(DEV), clean), dim=1).to(self.all_latents)

    def _build_target_context(self):
        """Target context forward over the committed clean latents (kv cache rebuilt from zero)."""
        m = self.models.target
        _zero_kv(self.target_kv)
        self._condition("T", self.target_ca, self.prev_prompt_embeds)
        m.model.block_mask = self._ctx_block_mask
        m(noisy_image_or_video=self._ctx_clean, conditional_dict=self._ctx_cond, timestep=self._ctx_timestep,
          kv_cache=self.target_kv, crossattn_cache=self.target_ca,
          current_start=self._ctx_start * FRAME_SEQ_LENGTH)
        m.model.block_mask = None
        self.counts[self.block_idx]["T_ctx"] += 1

    def _recompute_context(self):
        """Returns model_input_start_frame; mirrors recompute_kv_cache + the drafter context forward."""
        if self.block_idx == 0:
            _zero_kv(self.target_kv)
            _zero_kv(self.drafter_kv)
            if self.start_latents is None:
                return self.current_start_frame
            self.current_start_frame = self.start_latents.shape[1]       # the first block attends to the start image
            self.all_latents[:, :self.current_start_frame] = self.start_latents
        for block in self.models.target.model.blocks:
            block.self_attn.num_frame_per_block = self.nfpb
        start = min(self.current_start_frame, self.kv_cache_num_frames)
        clean = self._clean_context_frames()
        _zero_kv(self.drafter_kv)
        mask = self.models.target.model._prepare_blockwise_causal_attn_mask(
            device=str(clean.device), num_frames=clean.shape[1], frame_seqlen=FRAME_SEQ_LENGTH,
            num_frame_per_block=self.nfpb, local_attn_size=-1)
        ctx_t = torch.ones([clean.shape[0], clean.shape[1]], device=clean.device, dtype=torch.int64) * 0
        cond = {k: v.to(DEV, non_blocking=True) for k, v in self.conditional_dict.items()}
        cond["prompt_embeds"] = self.prev_prompt_embeds.to(DEV, non_blocking=True)
        self._ctx_clean, self._ctx_timestep, self._ctx_start, self._ctx_block_mask, self._ctx_cond = clean, ctx_t, start, mask, cond
        if not self.lazy_target_kv:
            self._build_target_context()
        d = self.models.drafter
        self._condition("D", self.drafter_ca, self.prev_prompt_embeds)
        d.model.block_mask = mask
        d(noisy_image_or_video=clean, conditional_dict=cond, timestep=ctx_t, kv_cache=self.drafter_kv,
          crossattn_cache=self.drafter_ca, current_start=start * FRAME_SEQ_LENGTH)
        d.model.block_mask = None
        self.counts[self.block_idx]["D_ctx"] += 1
        return start

    # ---- denoising -----------------------------------------------------------------------------------------
    def _denoise(self, model, kv, ca, start, noisy_input, step_noises, cond, key):
        steps = self.denoising_step_list
        pred = None
        self._condition(key, ca, self.current_prompt_embeds)
        for index, t in enumerate(steps):
            timestep = torch.ones([1, self.nfpb], device=noisy_input.device, dtype=torch.int64) * t
            cond["prompt_embeds"] = self.current_prompt_embeds.to(DEV, non_blocking=True)
            _, pred = model(noisy_image_or_video=noisy_input, conditional_dict=cond, timestep=timestep,
                            kv_cache=kv, crossattn_cache=ca, current_start=start * FRAME_SEQ_LENGTH)
            self.counts[self.block_idx][key] += 1
            if index < len(steps) - 1:
                nxt = steps[index + 1]
                noisy_input = self.scheduler.add_noise(
                    pred.flatten(0, 1), step_noises[index],
                    nxt * torch.ones([1 * self.nfpb], device=noisy_input.device, dtype=torch.long),
                ).unflatten(0, pred.shape[:2])
        return pred

    @torch.inference_mode()
    def generate_block(self):
        idx = self.block_idx
        if idx >= self.num_blocks:
            return None
        t0 = time.perf_counter()
        self.counts[idx] = {"D_ctx": 0, "D": 0, "T_ctx": 0, "T": 0}
        start = self._recompute_context()
        s, e = self.current_start_frame, self.current_start_frame + self.nfpb
        original = self.noise[:, s:e]
        cond = {k: v.to(DEV, non_blocking=True) for k, v in self.conditional_dict.items()}
        noisy_input = original.clone()
        step_noises = [torch.randn(*noisy_input.flatten(0, 1).shape, generator=self.rnd, device=noisy_input.device,
                                   dtype=torch.bfloat16) for _ in range(len(self.denoising_step_list) - 1)]
        is_anchor = idx in self.anchors
        pred = None
        if not (is_anchor and self.skip_draft_on_anchors):
            pred = self._denoise(self.models.drafter, self.drafter_kv, self.drafter_ca, start, noisy_input, step_noises, cond, "D")
        if is_anchor:
            if self.lazy_target_kv and (idx != 0 or self.has_start_image):
                self._build_target_context()
            pred = self._denoise(self.models.target, self.target_kv, self.target_ca, start, original.clone(), step_noises, cond, "T")
        self.all_latents[:, s:e] = pred
        self.last_pred = pred
        pixels, self.decode_vae_cache = self.models.vae_decoder(pred.to(DEV, non_blocking=True).half(), *self.decode_vae_cache)
        pixels = pixels.to(DEV, non_blocking=True)
        self.frame_context_cache.extend(pixels.split(1, dim=1))
        if idx == 0:
            pixels = pixels[:, 3:]
        event = torch.cuda.Event()
        event.record()
        self.frame_callback(pixels, event)
        torch.cuda.synchronize()
        self.block_times[idx] = time.perf_counter() - t0
        self.prev_prompt_embeds = self.current_prompt_embeds
        self.current_start_frame += self.nfpb
        self.block_idx += 1
        return pixels

    def generate(self):
        """Run all blocks; returns the committed latents [1, 3H, 16, h, w] (with a start image, its 3 latent frames
        come first: [1, 3H + 3, 16, h, w]; H is the block count actually generated)."""
        for _ in range(self.num_blocks):
            self.generate_block()
        return self.all_latents[:, :self.current_start_frame]


SpecARSession = StrideARSession  # old name, kept so existing code keeps working


# ---------------------------------------------------------------- stridear.engine's Krea backend
def _frames_uint8(pixels):
    """[1, n, 3, H, W] floats in 0..1 on the CPU -> uint8 [n, H, W, 3] (the conversion the mp4 writer has always done)."""
    return (pixels[0].permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()


class _EngineSession(_engine.Session):
    """stridear.engine.Session over a StrideARSession."""

    def __init__(self, backend, prompt, seed, blocks, anchors, **kw):
        self._backend, self._prompt, self._seed = backend, prompt, seed
        self._done, self._pixels, self._step_seconds, self._wall_seconds, self._closed = [], None, 0.0, None, False

        def on_frames(pixels, event):       # as the command line has always collected them, inside the block's time
            event.synchronize()
            self._pixels = pixels.cpu().add_(1.0).mul_(0.5).clamp_(0.0, 1.0)

        self._s = StrideARSession(backend.models, prompt, seed, blocks, anchors, frame_callback=on_frames, **kw)

    @property
    def blocks(self):
        return self._s.num_blocks

    @property
    def anchors(self):
        return sorted(self._s.anchors)

    @property
    def latents(self):
        return self._s.all_latents[:, :self._s.current_start_frame]

    def step(self):
        if self._closed:
            raise RuntimeError("this session is closed")
        t = time.perf_counter()
        s = self._s
        if s.generate_block() is None:
            return None
        i, pixels = s.block_idx - 1, self._pixels
        block = Block(i, i in s.anchors, s.block_times[i], lambda: _frames_uint8(pixels))
        self._done.append(block)
        self._step_seconds += time.perf_counter() - t
        return block

    def video(self):
        import numpy as np
        if self._closed:
            raise RuntimeError("this session is closed; call video() before close()")
        done = self._done
        return _engine.Video(
            backbone="krea", prompt=self._prompt, seed=self._seed, blocks=len(done),
            anchors=[a for a in self.anchors if a < len(done)], attention=self._backend.attention, kv_mode=None,
            fps=FPS, latents=self.latents, frames=np.concatenate([b.frames for b in done]) if done else None,
            seconds=self._step_seconds if self._wall_seconds is None else self._wall_seconds,
            block_seconds=[b.seconds for b in done])

    def close(self):
        if self._closed:
            return
        self._closed = True
        s = self._s
        for name in ("target_kv", "target_ca", "drafter_kv", "drafter_ca", "noise", "last_pred", "start_latents",
                     "conditional_dict", "current_prompt_embeds", "prev_prompt_embeds", "encode_vae_cache",
                     "decode_vae_cache"):
            setattr(s, name, None)
        s._ca_prompt = {"T": None, "D": None}
        s.frame_context_cache.clear()
        self._pixels = None
        torch.cuda.empty_cache()


class _EngineBackend:
    def __init__(self, weights, attention=None, text_encoder=None, transformer_device="cuda", text_encoder_device="cuda",
                 timestep_shift=5.0):
        torch.set_grad_enabled(False)       # as the command line and the other two backbones
        self._weights, self._text_encoder, self._text_encoder_device = os.path.abspath(weights), text_encoder, text_encoder_device
        self.models = Models(weights, timestep_shift=timestep_shift, attention=attention, text_encoder=text_encoder is True,
                             transformer_device=transformer_device, text_encoder_device=text_encoder_device)
        self.attention = self.models.attention

    def _need_text_encoder(self):
        if self.models.text_encoder is None:
            if self._text_encoder is False:
                raise RuntimeError("this engine was loaded with text_encoder=False: pass prompt_embeds, or load it "
                                   "without text_encoder=False")
            _set_model_folder(self._weights)
            self.models.text_encoder = load_text_encoder(self._text_encoder_device)

    def encode_prompts(self, prompts):
        self._need_text_encoder()
        return self.models.encode_prompts(prompts)

    def session(self, prompt, anchors, blocks, seed, k=None, prompt_embeds=None, steps=5, start_image=None,
                input_video=None, strength=0.8):
        if prompt_embeds is None:
            prompt_embeds = cached_prompt_embeds(prompt)      # the built-in example prompts need no text encoder
        if prompt_embeds is None:
            self._need_text_encoder()
        if input_video is not None and k is not None:
            # the block count is known only after the input video is read, so the schedule is built from it then
            anchors = lambda h: uniform_k(min(k, h), h)       # noqa: E731
        return _EngineSession(self, prompt, seed, blocks, anchors, prompt_embeds=prompt_embeds, num_denoising_steps=steps,
                              start_image=start_image, input_video=input_video, strength=strength)
