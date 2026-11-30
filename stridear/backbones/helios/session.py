# SPDX-License-Identifier: Apache-2.0
"""StrideAR decoder for Helios 14B: Helios-Base generates the target chunks, Helios-Distilled the others.

Helios-Base's own pipeline call runs unchanged (history windows, first-frame anchor, per-chunk noise draws, per-chunk
VAE decode); only its per-chunk sampler is replaced:
  target chunk  -> Base's stage-1 sampler (50 steps, classifier-free guidance 5.0)
  drafted chunk -> Distilled's stage-2 sampler (pyramid [2, 2, 2], guidance 1.0, amplified first chunk)
Both samplers start from the noise the native loop drew for that chunk.
"""
import os
import time

import numpy as np
import torch

from ...block import Block
from .loader import DRAFT, FRAMES_PER_CHUNK, HEIGHT, NEGATIVE_PROMPT, WIDTH, _helios, _transformer


def _to_uint8(v):
    return ((v[0].float().clamp(-1, 1) + 1) * 127.5).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()


class HeliosStrideAR:
    """Loads Helios-Base and Helios-Distilled from `weights` (see `stridear download --backbone helios`).

    The text encoder is used once, for `prompts`, and then freed so both 14B transformers fit on one 80 GB GPU.
    """

    def __init__(self, weights, prompts):
        from diffusers.models import AutoencoderKLWan
        HeliosPipeline = _helios("diffusers_version.pipeline_helios_diffusers").HeliosPipeline
        HeliosScheduler = _helios("diffusers_version.scheduling_helios_diffusers").HeliosScheduler
        replace_rope_with_flash_rope = _helios("modules.helios_kernels").replace_rope_with_flash_rope
        torch.set_grad_enabled(False)
        mb, md = os.path.join(weights, "Helios-Base"), os.path.join(weights, "Helios-Distilled")
        self.vae = AutoencoderKLWan.from_pretrained(mb, subfolder="vae", torch_dtype=torch.float32)
        self.base = HeliosPipeline.from_pretrained(mb, transformer=_transformer(mb), vae=self.vae,
                                                   scheduler=HeliosScheduler.from_pretrained(mb, subfolder="scheduler"),
                                                   torch_dtype=torch.bfloat16).to("cuda")
        replace_rope_with_flash_rope()
        self.embeds = {}
        for p in dict.fromkeys(prompts):
            pe, ne = self.base.encode_prompt(prompt=p, negative_prompt=NEGATIVE_PROMPT, do_classifier_free_guidance=True,
                                             device="cuda")
            self.embeds[p] = (pe.to(torch.bfloat16), ne.to(torch.bfloat16))
        self.base.text_encoder = None
        torch.cuda.empty_cache()
        self.dist = HeliosPipeline.from_pretrained(md, transformer=_transformer(md), vae=self.vae, text_encoder=None,
                                                   tokenizer=self.base.tokenizer,
                                                   scheduler=HeliosScheduler.from_pretrained(md, subfolder="scheduler"),
                                                   torch_dtype=torch.bfloat16).to("cuda")
        for p in (self.base, self.dist):
            p.set_progress_bar_config(disable=True)
        # Patch two methods instead of copying Helios's pipeline, so every other step stays Helios's own code.
        self._stage1 = self.base.stage1_sample
        self._decode = self.vae.decode
        self._chunks = None
        self.vae.decode = self._capture_decode

    def _capture_decode(self, *args, **kw):
        v = self._decode(*args, **kw)
        if self._chunks is not None:
            self._chunks.append(v[0])
        return v

    def _draft(self, kw, chunk):
        d = self.dist
        d._guidance_scale, d._attention_kwargs, d._current_timestep, d._interrupt = 1.0, kw.get("attention_kwargs"), None, False
        return d.stage2_sample(
            latents=kw["latents"], **DRAFT, prompt_embeds=kw["prompt_embeds"], negative_prompt_embeds=None, guidance_scale=1.0,
            indices_hidden_states=kw["indices_hidden_states"], indices_latents_history_short=kw["indices_latents_history_short"],
            indices_latents_history_mid=kw["indices_latents_history_mid"],
            indices_latents_history_long=kw["indices_latents_history_long"],
            latents_history_short=kw["latents_history_short"], latents_history_mid=kw["latents_history_mid"],
            latents_history_long=kw["latents_history_long"], attention_kwargs=kw.get("attention_kwargs"), device=kw["device"],
            transformer_dtype=kw["transformer_dtype"], use_zero_init=kw["use_zero_init"], zero_steps=kw["zero_steps"],
            is_amplify_first_chunk=(chunk == 0), callback_on_step_end=None,
            callback_on_step_end_tensor_inputs=kw["callback_on_step_end_tensor_inputs"], progress_bar=kw["progress_bar"])

    def generate(self, prompt, anchors, num_chunks, seed, block_callback=None):
        """Returns (latents [C, T, h, w], uint8 frames [N, 384, 640, 3], per-chunk seconds).
        block_callback(block): called with a `stridear.Block` (index, is_target, seconds) as each chunk's sampling
        finishes, after its time is taken; raising from it stops the video."""
        anchors, times, idx = set(anchors), [], [-1]

        def stage1(**kw):
            idx[0] += 1
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = self._stage1(**kw) if idx[0] in anchors else self._draft(kw, idx[0])
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            if block_callback is not None:
                block_callback(Block(idx[0], idx[0] in anchors, times[-1]))
            return out

        pe, ne = self.embeds[prompt]
        self._chunks = []
        torch.manual_seed(seed)                       # the distilled sampler draws from the global RNG
        self.base.stage1_sample = stage1
        try:
            out = self.base(prompt_embeds=pe, negative_prompt_embeds=ne, height=HEIGHT, width=WIDTH,
                            num_frames=num_chunks * FRAMES_PER_CHUNK, num_inference_steps=50, guidance_scale=5.0,
                            generator=torch.Generator("cuda").manual_seed(seed), output_type="latent")
            chunks, self._chunks = self._chunks, None
        finally:
            self.base.stage1_sample = self._stage1
            self._chunks = None
        latents = out.frames[0]
        assert len(chunks) == latents.shape[1] // 9, (len(chunks), tuple(latents.shape))
        frames = np.concatenate([_to_uint8(c) for c in chunks])
        frames = frames[:(len(frames) - 1) // 4 * 4 + 1]  # same trim as HeliosPipeline.__call__
        return latents, frames, times


HeliosSpecAR = HeliosStrideAR  # old name, kept so existing code keeps working


class _EngineBackend:
    """stridear.engine's Helios backend: whole videos through HeliosStrideAR.generate."""
    attention = None        # Helios runs its own attention code; no kernel is selected here

    def __init__(self, weights, prompts=None, attention=None):
        if attention is not None:
            raise TypeError("attention applies to the Krea and LongLive backbones only")
        if not prompts:
            raise TypeError("helios needs prompts=[...] at load: its text encoder is freed after encoding them")
        self.models = HeliosStrideAR(weights, prompts)

    def generate(self, prompt, anchors, blocks, seed, block_callback=None):
        from ...engine import Video
        if prompt not in self.models.embeds:
            raise ValueError("this prompt was not in the prompts given to load(); Helios encodes its prompts at load "
                             "and then frees its text encoder")
        t = time.perf_counter()
        latents, frames, block_seconds = self.models.generate(prompt, anchors, blocks, seed, block_callback=block_callback)
        seconds = time.perf_counter() - t
        return Video(backbone="helios", prompt=prompt, seed=seed, blocks=blocks, anchors=sorted(anchors), attention=None,
                     kv_mode=None, fps=16, latents=latents, frames=frames, seconds=seconds, block_seconds=block_seconds)
