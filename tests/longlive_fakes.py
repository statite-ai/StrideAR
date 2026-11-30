# SPDX-License-Identifier: Apache-2.0
"""Stand-ins for LongLive's models, small enough for a CPU, around the real pipeline code.

What is real: upstream's CausalDiffusionInferencePipeline (its block loop, caches and scheduler), LongLiveStrideAR,
LongLiveSession, the UniPC scheduler, and the Wan 2.2 VAE's architecture (tiny, random weights).
What is fake: the two diffusion models and the text encoder. The fake model's output depends on everything a session
could get wrong: its input, the prompt, the timestep, what the KV cache holds and where its indices point, whether the
cross-attention cache was re-initialised, every setting upstream writes onto the DiT, and the gradient mode. So a
session that differs from the patched path in any of those gives different latents here.
"""
import types

import torch
from torch import nn

LATENT = [48, 4, 4]          # channels, height, width of a latent frame (the real one is 48 x 44 x 80)


class _FakeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.max_attention_size, self.sink_size, self.global_sink_size, self.local_attn_size = 24 * 880, 0, 0, 24


class _FakeDiT(nn.Module):
    """Carries the attributes CausalWanModel has and inference() writes."""

    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(torch.randn(LATENT[0], generator=g) * 0.5, requires_grad=False)
        self.blocks = nn.ModuleList([_FakeAttention() for _ in range(3)])
        self.local_attn_size, self.sink_size, self.num_frame_per_block = 24, 0, 1
        self.t_scale, self.use_relative_rope, self.rope_method, self.original_seq_len = 1.0, False, "linear", None
        self.rope_temporal_offset, self.kv_quant_config, self.independent_first_frame = 0.0, None, False

    def settings(self):
        s = self.local_attn_size + 3 * self.num_frame_per_block + 5 * float(self.rope_temporal_offset) + 7 * self.t_scale
        s += 11 * int(self.use_relative_rope) + (0 if torch.is_grad_enabled() else 13)       # as the RoPE path does
        for i, m in enumerate(self.blocks):
            s += (i + 1) * (m.max_attention_size * 1e-3 + 17 * m.sink_size + 19 * m.global_sink_size)
        return s


class FakeWrapper(nn.Module):
    """Stands in for WanDiffusionWrapper: same call, returns (flow prediction, None)."""

    def __init__(self, seed):
        super().__init__()
        self.model = _FakeDiT(seed)
        self.calls = 0

    def forward(self, noisy_image_or_video, conditional_dict, timestep, kv_cache, crossattn_cache, current_start,
                cache_start=None):
        self.calls += 1
        x = noisy_image_or_video.float()
        tokens = x.shape[1] * (x.shape[3] * x.shape[4] // 4)
        kv, ca = kv_cache[0], crossattn_cache[0]
        if not ca["is_init"]:                               # the prompt reaches the model through this cache
            ca["k"][:] = conditional_dict["prompt_embeds"].float().mean().to(ca["k"].dtype)
            ca["is_init"] = True
        local_end, global_end = int(kv["local_end_index"].item()), int(kv["global_end_index"].item())
        context = kv["k"][:, :local_end].float().mean() if local_end else x.new_zeros(())
        phase = 2.0 * context + 1.5 * ca["k"].float().mean() + 0.2 * timestep.float().mean() / 1000 \
            + 0.11 * current_start / tokens + 0.07 * (cache_start if cache_start is not None else -tokens) / tokens \
            + 0.05 * global_end / tokens + 0.13 * local_end / tokens + 0.3 * float(kv["pinned_start"].item()) \
            + 0.3 * float(kv["pinned_len"].item()) + 0.01 * self.model.settings()
        flow = 0.5 * torch.sin(x * self.model.weight.view(1, 1, -1, 1, 1) + phase)      # bounded, never saturated
        if bool((timestep == 0).all()):                     # a clean pass writes the block into the KV cache
            size, sink = kv["k"].shape[1], self.model.blocks[0].global_sink_size * (tokens // x.shape[1])
            if current_start >= global_end:                 # a new block; otherwise it rewrites the last one
                if local_end + tokens > size:               # roll, keeping the sink
                    kv["k"][:, sink:size - tokens] = kv["k"][:, sink + tokens:size].clone()
                    local_end = size - tokens
                start = local_end
                kv["local_end_index"].fill_(local_end + tokens)
                kv["global_end_index"].fill_(current_start + tokens)
            else:
                start = max(local_end - tokens, 0)
            # which model wrote it, and what it could see when it did, both show
            wrote = 0.25 * torch.sin(3 * x.mean() + self.model.weight.sum() + 5 * context)
            kv["k"][:, start:start + tokens] = wrote.to(kv["k"].dtype)
        return flow.to(noisy_image_or_video.dtype), None


class FakeTextEncoder:
    def __init__(self, device="cpu"):
        self.device = device

    def __call__(self, text_prompts):
        rows = [torch.full((512, 8), (sum(map(ord, p)) % 97) / 97.0) for p in text_prompts]
        return {"prompt_embeds": torch.stack(rows).to(self.device, torch.bfloat16)}


def _tiny_vae():
    """The Wan 2.2 VAE's own classes with small dimensions and random weights; `decode` is upstream's."""
    import importlib
    wrapper_mod = importlib.import_module("stridear._vendor.longlive.utils.wan_5b_wrapper")
    vae2_2 = importlib.import_module("stridear._vendor.longlive.wan_5b.modules.vae2_2")
    torch.manual_seed(0)
    model = vae2_2.WanVAE_(dim=16, dec_dim=16, z_dim=LATENT[0], dim_mult=[1, 2, 4, 4], num_res_blocks=1,
                           attn_scales=[], temperal_downsample=[True, True, False], dropout=0.0).eval().requires_grad_(False)
    vae = object.__new__(wrapper_mod.WanVAEWrapper)
    nn.Module.__init__(vae)
    vae.mean, vae.std = torch.zeros(LATENT[0]), torch.ones(LATENT[0])
    vae.model = model.to(torch.bfloat16)
    return vae


def fake_models(vae=True, device="cpu"):
    """A `Models` look-alike: the real pipeline around fake generators. LongLiveStrideAR is not constructed."""
    import importlib
    import os
    from omegaconf import OmegaConf
    pipeline_mod = importlib.import_module("stridear._vendor.longlive.pipeline")
    normalize_config = importlib.import_module("stridear._vendor.longlive.utils.config").normalize_config
    root = os.path.dirname(os.path.abspath(importlib.import_module("stridear._vendor.longlive").__file__))
    config = normalize_config(OmegaConf.load(os.path.join(root, "configs", "inference.yaml")))
    config.inference.streaming_vae = False
    config.inference.vae_device = None
    config.inference.sampling_steps = 4
    config.data.image_or_video_shape = [1, 16, *LATENT]
    config.image_or_video_shape = [1, 16, *LATENT]
    config = normalize_config(config)
    device = torch.device(device)
    pipe = pipeline_mod.CausalDiffusionInferencePipeline(config, device=device, generator=FakeWrapper(1).to(device),
                                                        text_encoder=FakeTextEncoder(device), vae=(_tiny_vae() if vae else nn.Module()).to(device))
    return types.SimpleNamespace(pipe=pipe, target=pipe.generator, drafter=FakeWrapper(2).to(device), config=config, device=device,
                                 attention="fake", weights="fake")


def fake_engine(device="cpu"):
    """A stridear.engine.Engine on the fake models, through the real LongLive backend."""
    from stridear import engine
    from stridear.backbones.longlive.session import _EngineBackend
    backend = object.__new__(_EngineBackend)
    backend.models, backend.attention, backend._patched = fake_models(device=device), "fake", None
    return engine.Engine("longlive", backend)
