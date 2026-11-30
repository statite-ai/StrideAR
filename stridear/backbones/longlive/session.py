# SPDX-License-Identifier: Apache-2.0
"""StrideAR decoder for LongLive-2.0 5B: the 4-step generator (target) generates the k scheduled blocks, the 2-step
generator (the same network with NVIDIA's 2-step DMD LoRA merged, shipped as `model_te.pt`) drafts the rest.

LongLive's own `CausalDiffusionInferencePipeline.inference` runs unchanged (block loop, UniPC scheduler, rolling KV
cache with sink, VAE). Two seams are patched for the duration of a call:
  pipe.generator                    -> a dispatcher that routes each forward to the target or the drafter
  pipe._initialize_sample_scheduler -> the 4-step scheduler on target blocks, the 2-step one otherwise
                                       (LongLive calls it once per block, right before the block's denoising loop)

A LongLive block is 8 latent frames = 32 video frames at 24 fps (the first block gives 29). Target and drafter
share one KV cache (`kv_mode="shared"`): the drafter writes its blocks' keys and values with its own clean pass, the
target writes the scheduled blocks', and each reads whatever is there. Two slower variants keep separate caches and
rebuild the target's before each scheduled block: `replay` (clean-pass every drafted block since the last scheduled
one; exact, the target cache is bit for bit what a target-only run would hold for those latents) and `window` (only
the last 3 blocks, the attention window; exact when the gap is at most 3 blocks).
"""
import contextlib
import dataclasses
import os
import time
import warnings

import torch

from ... import engine as _engine
from ...block import Block
from .loader import DRAFTER_STEPS, FPS, TARGET_STEPS, Models, _longlive


class _Dispatcher(torch.nn.Module):
    """Stands in for pipe.generator (a registered child module of the pipeline); attribute reads it does not own go
    to the target wrapper, which the pipeline inspects (`.model`, named_modules)."""

    def __init__(self, engine):
        super().__init__()
        object.__setattr__(self, "_e", engine)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._e.target, name)

    def forward(self, **kw):
        return self._e._forward(**kw)


class LongLiveStrideAR:
    """The decoder. `generate(prompt, anchors, num_blocks, seed)` -> (latents [1, 8H, 48, h, w], uint8 frames
    [N, 704, 1280, 3], per-block seconds). `kv_mode` may be changed between videos."""

    def __init__(self, models, kv_mode="shared"):
        assert kv_mode in ("shared", "replay", "window"), kv_mode
        self.models, self.pipe, self.target, self.drafter = models, models.pipe, models.target, models.drafter
        self.kv_mode = kv_mode
        pipe = self.pipe
        self.nfpb, self.fsl = pipe.num_frame_per_block, pipe.frame_seq_length
        self.bt = self.nfpb * self.fsl
        self.sink_tokens = (pipe.sink_size or 0) * self.fsl
        self.window_blocks = pipe.local_attn_size // self.nfpb - 1
        dev, dt = next(self.target.parameters()).device, next(self.target.parameters()).dtype
        # the drafter gets the runtime settings inference() puts on the target's model, and its own caches
        self.drafter.model.num_frame_per_block = self.nfpb
        saved = pipe.generator
        pipe.generator = self.drafter
        try:
            pipe._set_all_modules_max_attention_size(pipe.local_attn_size)
            if pipe.sink_size is not None:
                pipe._set_all_modules_sink_size(pipe.sink_size)
            pipe._set_all_modules_global_sink_size(pipe.global_sink_size)
            dd = pipe._dit_model
            dd.local_attn_size = pipe.local_attn_size
            dd.use_relative_rope = pipe.use_relative_rope
            dd.rope_temporal_offset = 0.0
            if pipe.inference_t_scale is not None:
                dd.t_scale = pipe.inference_t_scale
            if pipe._rope_method_override is not None:
                dd.rope_method = pipe._rope_method_override
            if pipe._original_seq_len_override is not None:
                dd.original_seq_len = pipe._original_seq_len_override
            pipe.kv_cache_pos = pipe.crossattn_cache_pos = None
            pipe._initialize_crossattn_cache(batch_size=1, dtype=dt, device=dev)
            self.drafter_ca = pipe.crossattn_cache_pos
            self.drafter_kv = None                                        # built on first use of replay/window
            pipe.kv_cache_pos = pipe.crossattn_cache_pos = None
        finally:
            pipe.generator = saved
        self._orig_sched = pipe._initialize_sample_scheduler
        self.dispatcher = _Dispatcher(self)
        self.block_callback = None

    # ---- the pipeline seams -----------------------------------------------------------------------------
    def _install(self):
        self.pipe.generator = self.dispatcher
        self.pipe._initialize_sample_scheduler = self._scheduler

    def _remove(self):
        self.pipe.generator = self.target
        self.pipe._initialize_sample_scheduler = self._orig_sched

    def _begin(self, anchors, num_blocks):
        self.anchors, self.H, self.block = set(anchors), num_blocks, -1
        self.latents, self.target_last = {}, -1
        self.counts, self.t_start, self.block_s = {}, {}, {}
        for c in self.drafter_ca:
            c["is_init"] = False
        if self.kv_mode != "shared":
            if self.drafter_kv is None:
                dev, dt = next(self.target.parameters()).device, next(self.target.parameters()).dtype
                saved = self.pipe.kv_cache_pos
                self.pipe.kv_cache_pos = None
                self.pipe._initialize_kv_cache(batch_size=1, dtype=dt, device=dev)
                self.drafter_kv, self.pipe.kv_cache_pos = self.pipe.kv_cache_pos, saved
            for kv in self.drafter_kv:
                d = kv["global_end_index"].device
                kv["global_end_index"] = torch.tensor([0], dtype=torch.long, device=d)
                kv["local_end_index"] = torch.tensor([0], dtype=torch.long, device=d)
                kv["pinned_start"].fill_(-1)
                kv["pinned_len"].zero_()

    def _scheduler(self, noise):
        torch.cuda.synchronize()
        now = time.perf_counter()
        if self.block >= 0 and self.block not in self.block_s:
            self.block_s[self.block] = now - self.t_start[self.block]
        self.block += 1
        b = self.block
        self.t_start[b] = now
        self.counts[b] = {"T": 0, "T_clean": 0, "T_rebuild": 0, "D": 0, "D_clean": 0}
        for c in self.drafter_ca:
            c["is_init"] = False
        if b in self.anchors:
            return self._orig_sched(noise)
        saved = self.pipe.sampling_steps
        self.pipe.sampling_steps = DRAFTER_STEPS
        try:
            return self._orig_sched(noise)
        finally:
            self.pipe.sampling_steps = saved

    def _close_block(self, b):
        """A block's last forward is its clean pass; time the block there, so a host's VAE decode after the loop is
        not counted into the last block."""
        torch.cuda.synchronize()
        self.block_s[b] = time.perf_counter() - self.t_start[b]
        if self.block_callback is not None:      # after the block's time is taken, so the callback is not counted
            self.block_callback(Block(b, b in self.anchors, self.block_s[b]))

    def _finish(self):
        torch.cuda.synchronize()
        if self.block >= 0 and self.block not in self.block_s:
            self.block_s[self.block] = time.perf_counter() - self.t_start[self.block]
        return [self.block_s[b] for b in range(self.H) if b in self.block_s]   # a stopped video has fewer

    def _forward(self, noisy_image_or_video, conditional_dict, timestep, kv_cache, crossattn_cache, current_start,
                 cache_start=None, **extra):
        b = current_start // self.bt
        assert b == self.block, (b, self.block)
        clean = bool((timestep == 0).all())
        target_kv, target_ca = kv_cache, crossattn_cache
        d_kv = target_kv if self.kv_mode == "shared" else self.drafter_kv
        call = dict(conditional_dict=conditional_dict, timestep=timestep, current_start=current_start,
                    cache_start=cache_start, **extra)
        if b in self.anchors:
            if not clean and self.counts[b]["T"] == 0 and self.kv_mode != "shared":
                self._rebuild_target(b, target_kv, target_ca, conditional_dict, cache_start)
            out = self.target(noisy_image_or_video=noisy_image_or_video, kv_cache=target_kv, crossattn_cache=target_ca, **call)
            self.counts[b]["T_clean" if clean else "T"] += 1
            if clean:
                self.latents[b] = noisy_image_or_video
                self.target_last = b
                if self.kv_mode != "shared" and any(j not in self.anchors for j in range(b + 1, self.H)):
                    # separate caches: the drafter's must hold every block, so it clean-passes the target's too
                    self.drafter(noisy_image_or_video=noisy_image_or_video, kv_cache=d_kv, crossattn_cache=self.drafter_ca, **call)
                    self.counts[b]["D_clean"] += 1
                self._close_block(b)
            return out
        out = self.drafter(noisy_image_or_video=noisy_image_or_video, kv_cache=d_kv, crossattn_cache=self.drafter_ca, **call)
        self.counts[b]["D_clean" if clean else "D"] += 1
        if clean:
            self.latents[b] = noisy_image_or_video
            self._close_block(b)
        return out

    def _rebuild_target(self, b, target_kv, target_ca, conditional_dict, cache_start):
        first_missing = self.target_last + 1
        if first_missing >= b:
            return
        start = first_missing
        if self.kv_mode == "window" and b - start > self.window_blocks:
            start = b - self.window_blocks
            for kv in target_kv:              # keep the sink only; the next clean pass lands right after it
                d = kv["global_end_index"].device
                kv["global_end_index"] = torch.tensor([start * self.bt], dtype=torch.long, device=d)
                kv["local_end_index"] = torch.tensor([self.sink_tokens], dtype=torch.long, device=d)
        for blk in range(start, b):
            lat = self.latents[blk]
            ts = torch.zeros([lat.shape[0], lat.shape[1]], device=lat.device, dtype=torch.float32)
            self.target(noisy_image_or_video=lat, conditional_dict=conditional_dict, timestep=ts, kv_cache=target_kv,
                        crossattn_cache=target_ca, current_start=blk * self.bt,
                        cache_start=(blk * self.bt) if cache_start is not None else None)
            self.counts[b]["T_rebuild"] += 1
        self.target_last = b - 1

    # ---- public ----------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def wrap(self, anchors, num_blocks, block_callback=None):
        """Make the next `pipe.inference(...)` call a StrideAR run (for hosts that drive LongLive's pipeline
        themselves, such as LongLive's inference.py): `with engine.wrap(uniform_k(2, 24), 24): pipe.inference(...)`.
        Afterwards `engine.block_seconds` holds the per-block times. `block_callback(block)`, if given, is called
        with a `stridear.Block` (index, is_target, seconds) as each block finishes (a progress bar; raising from it
        stops the video, and the exception reaches the caller)."""
        self._begin(anchors, num_blocks)
        self._install()
        self.block_callback = block_callback
        try:
            yield self
        finally:
            self.block_callback = None
            self._remove()
            self.block_seconds = self._finish()

    def generate(self, prompt, anchors, num_blocks, seed, decode=True, block_callback=None):
        """anchors: the target's blocks (e.g. uniform_k(k, num_blocks)); an empty set drafts every block.
        block_callback(block): called with a `stridear.Block` (index, is_target, seconds) as each block finishes;
        raising from it stops the video."""
        inference_utils = _longlive("utils.inference_utils")
        prepare_single_prompt_inputs, video_to_uint8 = inference_utils.prepare_single_prompt_inputs, inference_utils.video_to_uint8
        self.models.config.num_output_frames = num_blocks * self.nfpb
        gen = torch.Generator(device=self.models.device).manual_seed(seed)
        noise, prompts = prepare_single_prompt_inputs(self.models.config, prompt, self.models.device, generator=gen)
        with self.wrap(anchors, num_blocks, block_callback):
            latents = self.pipe.inference(noise=noise, text_prompts=prompts, return_latents=True)
        times = self.block_seconds
        frames = None
        if decode:
            video = self.pipe.vae.decode_to_pixel(latents)
            frames = video_to_uint8((video * 0.5 + 0.5).clamp(0, 1)).numpy()          # [T, 704, 1280, 3]
            del video
        return latents, frames, times


LongLiveSpecAR = LongLiveStrideAR  # old name, kept so existing code keeps working


# ---------------------------------------------------------------- a video one block at a time
_IGNORED_ENV = ("LLV2_PROFILE", "LLV2_TIME", "LLV2_DUMP_LATENT_DIR")
_warned_env = False


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _check_supported(pipe, target, prompt):
    """LongLiveSession runs the text-to-video path of `CausalDiffusionInferencePipeline.inference` and nothing else.
    Anything in the configuration that would make upstream produce a different video is refused, not ignored."""
    global _warned_env
    no = []
    if pipe.guidance_scale != 1.0:
        no.append(f"classifier-free guidance (guidance_scale={pipe.guidance_scale})")
    if pipe.independent_first_frame:
        no.append("independent_first_frame")
    if pipe.quantize_kv:
        no.append("KV quantisation (kv_quant)")
    if pipe.shot_clean_recache:
        no.append("shot_clean_recache")
    if pipe.streaming_vae or pipe.async_vae or pipe.vae_device is not None:
        no.append("a streaming, asynchronous or separate-device VAE")
    if pipe.inference_t_scale is not None or pipe._rope_method_override is not None \
            or pipe._original_seq_len_override is not None or pipe.use_relative_rope:
        no.append("a t_scale or RoPE override")
    if pipe.sample_solver != "unipc":
        no.append(f"the {pipe.sample_solver} solver")
    if hasattr(target.model, "base_model"):
        no.append("a LoRA-wrapped generator")
    if not (hasattr(pipe.vae, "model") and hasattr(pipe.vae.model, "decoder") and hasattr(pipe.vae.model, "conv2")):
        no.append("a VAE other than the Wan 2.2 VAE")
    if no:
        raise NotImplementedError("LongLiveSession does not support " + "; ".join(no) +
                                  ". Use LongLiveStrideAR (the patched pipeline) for these.")
    if isinstance(prompt, str) and prompt.startswith(pipe.scene_cut_prefix):
        raise ValueError(f"a prompt starting with {pipe.scene_cut_prefix!r} asks LongLive for a scene cut at every "
                         f"block; LongLiveSession does not do multi-shot videos")
    seen = [name for name in _IGNORED_ENV if os.environ.get(name, "").strip() not in ("", "0")]
    if seen and not _warned_env:
        _warned_env = True
        warnings.warn(f"LongLiveSession ignores {', '.join(seen)}: no profile, timing line or latent dump is written. "
                      f"They apply to LongLiveStrideAR (the patched pipeline).", stacklevel=3)


class _DitSettings:
    """The settings upstream's inference() writes onto the DiT for the length of a video and restores afterwards,
    here for the length of one step, on one model. Every session writes the same values."""

    def __init__(self, wrapper, pipe):
        self.dit = wrapper.model
        self.values = dict(local_attn_size=pipe.local_attn_size, use_relative_rope=pipe.use_relative_rope,
                           rope_temporal_offset=0.0, num_frame_per_block=pipe.num_frame_per_block)
        target = 32760 if pipe.local_attn_size == -1 else int(pipe.local_attn_size) * pipe.frame_seq_length
        per_module = dict(max_attention_size=target, sink_size=pipe.sink_size, global_sink_size=pipe.global_sink_size)
        self.modules = [(m, name, value) for m in self.dit.modules() for name, value in per_module.items()
                        if hasattr(m, name)]

    def __enter__(self):
        self.saved = [(self.dit, name, getattr(self.dit, name)) for name in self.values if hasattr(self.dit, name)]
        self.saved += [(m, name, getattr(m, name)) for m, name, _ in self.modules]
        for name, value in self.values.items():
            setattr(self.dit, name, value)
        for m, name, value in self.modules:
            setattr(m, name, value)

    def __exit__(self, *exc):
        for obj, name, value in self.saved:
            setattr(obj, name, value)


class LongLiveSession(_engine.Session):
    """One LongLive video, one block per `step()`. The same forwards, in the same order, as LongLiveStrideAR runs
    through upstream's pipeline, so the latents are bit for bit the same; but every piece of per-video state (KV caches,
    cross-attention caches, noise, latents, the kv-mode bookkeeping, the VAE's decode cache) is on this object, and
    nothing on the pipeline is patched. Several sessions can be open on one `Models` and take turns.

    kv_mode   "shared" (one KV cache for target and drafter), "replay" or "window" (separate caches; see the module
              docstring). Fixed for the session.
    decode    "block": each step decodes its block and `Block.frames` holds them (29 frames, then 32 per block);
              "video": `video()` decodes the whole video at once, as LongLiveStrideAR.generate does;
              False: latents only.

    A session and the patched path (LongLiveStrideAR.generate, or a host inside `wrap()`) must not run at the same
    time on one `Models`: the patched path replaces the pipeline's generator for the length of its video.
    """

    def __init__(self, models, prompt, anchors, num_blocks, seed, *, kv_mode="shared", decode="block", attention=None):
        if kv_mode not in ("shared", "replay", "window"):
            raise ValueError(f"kv_mode={kv_mode!r}; choose shared, replay or window")
        if decode not in ("block", "video", False):
            raise ValueError(f"decode={decode!r}; choose 'block', 'video' or False")
        pipe = models.pipe
        _check_supported(pipe, models.target, prompt)
        self.models, self.prompt, self.seed, self.kv_mode, self.decode, self._attention = models, prompt, seed, kv_mode, decode, attention
        self.blocks, self.anchors = int(num_blocks), sorted(set(anchors))
        self._anchors = set(self.anchors)
        self.nfpb, self.fsl = pipe.num_frame_per_block, pipe.frame_seq_length
        self.bt = self.nfpb * self.fsl
        self.sink_tokens = (pipe.sink_size or 0) * self.fsl
        self.window_blocks = pipe.local_attn_size // self.nfpb - 1
        self.device = models.device
        self.closed, self._block, self._done, self._step_seconds, self._wall_seconds = False, 0, [], 0.0, None
        self.counts, self.block_seconds, self._target_last, self._block_latents = {}, [], -1, {}
        self._settings = [_DitSettings(models.target, pipe), _DitSettings(models.drafter, pipe)]
        with torch.no_grad():
            encode_prompt_blocks = _longlive("utils.prompt_conditioning").encode_prompt_blocks
            dtype = torch.bfloat16
            # the noise exactly as prepare_single_prompt_inputs draws it, and the prompt encoded as inference() does
            gen = torch.Generator(device=self.device).manual_seed(seed)
            self._noise = torch.randn([1, self.blocks * self.nfpb, *models.config.image_or_video_shape[2:]],
                                      device=self.device, dtype=dtype, generator=gen)
            _, self._cond = encode_prompt_blocks(pipe.text_encoder, [[prompt] * self.blocks], 1)
            self._output = torch.zeros_like(self._noise)
            # the target's caches take the noise's dtype, as in the pipeline; the drafter's own take the model's, as
            # LongLiveStrideAR allocates them (both are BF16 with the real models)
            model_dtype = next(models.target.parameters()).dtype
            self._target_kv = self._kv_cache(dtype)
            self._drafter_kv = self._target_kv if kv_mode == "shared" else self._kv_cache(model_dtype)
            self._target_ca, self._drafter_ca = self._crossattn_cache(dtype), self._crossattn_cache(model_dtype)
        self._feat_map, self._decoded_latent_frames, self._frames = None, 0, []

    # ---- caches, with the fields and shapes of the pipeline's _initialize_kv_cache / _initialize_crossattn_cache
    def _kv_cache(self, dtype):
        pipe, cfg = self.models.pipe, _longlive("utils.config").wan_default_config[self.models.pipe.model_name]
        size = (pipe.local_attn_size if pipe.local_attn_size != -1 else 3 * self.nfpb) * self.fsl
        index = lambda v: torch.tensor([v], dtype=torch.long, device=self.device)       # noqa: E731
        return [{"k": torch.zeros([1, size, cfg["num_heads"], cfg["head_dim"]], dtype=dtype, device=self.device),
                 "v": torch.zeros([1, size, cfg["num_heads"], cfg["head_dim"]], dtype=dtype, device=self.device),
                 "quantized": False, "block_token_size": self.bt, "max_blocks": size // self.bt,
                 "num_heads": cfg["num_heads"], "num_filled_blocks": 0, "global_end_index": index(0),
                 "local_end_index": index(0), "pinned_start": index(-1), "pinned_len": index(0)}
                for _ in range(pipe.num_transformer_blocks)]

    def _crossattn_cache(self, dtype):
        pipe, cfg = self.models.pipe, _longlive("utils.config").wan_default_config[self.models.pipe.model_name]
        return [{"k": torch.zeros([1, 512, cfg["num_heads"], cfg["head_dim"]], dtype=dtype, device=self.device),
                 "v": torch.zeros([1, 512, cfg["num_heads"], cfg["head_dim"]], dtype=dtype, device=self.device),
                 "is_init": False} for _ in range(pipe.num_transformer_blocks)]

    @property
    def latents(self):
        """The latents generated so far, [1, 8 * blocks done, 48, h, w]."""
        return self._output[:, :self._block * self.nfpb]

    # ---- one block ---------------------------------------------------------------------------------------------
    def _rebuild_target(self, b, call):
        """replay / window: the target clean-passes the drafted blocks it has not seen (LongLiveStrideAR._rebuild_target)."""
        start = self._target_last + 1
        if start >= b:
            return
        if self.kv_mode == "window" and b - start > self.window_blocks:
            start = b - self.window_blocks
            for kv in self._target_kv:              # keep the sink only; the next clean pass lands right after it
                d = kv["global_end_index"].device
                kv["global_end_index"] = torch.tensor([start * self.bt], dtype=torch.long, device=d)
                kv["local_end_index"] = torch.tensor([self.sink_tokens], dtype=torch.long, device=d)
        for blk in range(start, b):
            lat = self._block_latents[blk]
            ts = torch.zeros([lat.shape[0], lat.shape[1]], device=lat.device, dtype=torch.float32)
            self.models.target(noisy_image_or_video=lat, conditional_dict=call["conditional_dict"], timestep=ts,
                               kv_cache=self._target_kv, crossattn_cache=self._target_ca, current_start=blk * self.bt,
                               cache_start=blk * self.bt)
            self.counts[b]["T_rebuild"] += 1
        self._target_last = b - 1

    def _generate_block(self, b):
        pipe, models = self.models.pipe, self.models
        FlowUniPCMultistepScheduler = _longlive("wan_5b.utils.fm_solvers_unipc").FlowUniPCMultistepScheduler
        is_target = b in self._anchors
        s = b * self.nfpb
        cond = self._cond[b]
        for c in self._target_ca:                   # as the pipeline at the start of each block
            c["is_init"] = False
        latents = self._noise[:, s:s + self.nfpb]
        _sync(self.device)
        t0 = time.perf_counter()
        counts = self.counts[b] = {"T": 0, "T_clean": 0, "T_rebuild": 0, "D": 0, "D_clean": 0}
        for c in self._drafter_ca:
            c["is_init"] = False
        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=pipe.num_train_timesteps, shift=1, use_dynamic_shifting=False)
        scheduler.set_timesteps(TARGET_STEPS if is_target else DRAFTER_STEPS, device=self.device, shift=pipe.shift)
        call = dict(conditional_dict=cond, current_start=s * self.fsl, cache_start=s * self.fsl)
        model, kv, ca, key = (models.target, self._target_kv, self._target_ca, "T") if is_target else \
                             (models.drafter, self._drafter_kv, self._drafter_ca, "D")
        for t in scheduler.timesteps:
            timestep = t * torch.ones([1, self.nfpb], device=self.device, dtype=torch.float32)
            if is_target and counts["T"] == 0 and self.kv_mode != "shared":
                self._rebuild_target(b, call)
            flow_pred, _ = model(noisy_image_or_video=latents, timestep=timestep, kv_cache=kv, crossattn_cache=ca, **call)
            counts[key] += 1
            latents = scheduler.step(flow_pred, t, latents, return_dict=False)[0]
        self._output[:, s:s + self.nfpb] = latents
        # the clean pass writes the block into the KV cache
        clean = timestep * 0
        model(noisy_image_or_video=latents, timestep=clean, kv_cache=kv, crossattn_cache=ca, **call)
        counts[key + "_clean"] += 1
        if self.kv_mode != "shared":
            self._block_latents[b] = latents      # what the target's rebuild clean-passes
        if is_target:
            self._target_last = b
            if self.kv_mode != "shared" and any(j not in self._anchors for j in range(b + 1, self.blocks)):
                # separate caches: the drafter's must hold every block, so it clean-passes the target's too
                models.drafter(noisy_image_or_video=latents, timestep=clean, kv_cache=self._drafter_kv,
                               crossattn_cache=self._drafter_ca, **call)
                counts["D_clean"] += 1
        _sync(self.device)
        return latents, is_target, time.perf_counter() - t0

    def _decode_block(self, latents):
        """The Wan 2.2 VAE's `decode` for one block, carrying its feature cache on the session instead of clearing it:
        the same decoder call per latent frame, in the same order, as a whole-video decode makes."""
        vae = self.models.pipe.vae
        m, vae2_2 = vae.model, _longlive("wan_5b.modules.vae2_2")
        if self._feat_map is None:
            self._feat_map = [None] * vae2_2.count_conv3d(m.decoder)
        z = latents.permute(0, 2, 1, 3, 4)
        mean, inv_std = vae.mean.to(device=z.device, dtype=z.dtype), 1.0 / vae.std.to(device=z.device, dtype=z.dtype)
        z = z / inv_std.view(1, m.z_dim, 1, 1, 1) + mean.view(1, m.z_dim, 1, 1, 1)
        x = m.conv2(z)
        out = None
        for i in range(x.shape[2]):
            first = self._decoded_latent_frames == 0
            piece = m.decoder(x[:, :, i:i + 1, :, :], feat_cache=self._feat_map, feat_idx=[0], first_chunk=first)
            out = piece if out is None else torch.cat([out, piece], 2)
            self._decoded_latent_frames += 1
        video = vae2_2.unpatchify(out, patch_size=2).float().clamp_(-1, 1).permute(0, 2, 1, 3, 4)
        video_to_uint8 = _longlive("utils.inference_utils").video_to_uint8
        return video_to_uint8((video * 0.5 + 0.5).clamp(0, 1))          # uint8 [n, H, W, 3] on the CPU

    def step(self):
        if self.closed:
            raise RuntimeError("this session is closed")
        b = self._block
        if b >= self.blocks:
            return None
        t = time.perf_counter()
        with torch.no_grad(), contextlib.ExitStack() as stack:
            for settings in self._settings:             # written onto both models for this step, restored after it
                stack.enter_context(settings)
            latents, is_target, seconds = self._generate_block(b)
            frames = decode_seconds = None
            if self.decode == "block":
                t1 = time.perf_counter()
                frames = self._decode_block(latents)
                _sync(self.device)
                decode_seconds = time.perf_counter() - t1
                self._frames.append(frames)
        self._block += 1
        self.block_seconds.append(seconds)
        block = Block(b, is_target, seconds, None if frames is None else (lambda: frames.numpy()), decode_seconds)
        self._done.append(block)
        self._step_seconds += time.perf_counter() - t
        return block

    def video(self):
        """The video generated so far. With decode="video" the whole video is decoded here, as
        LongLiveStrideAR.generate decodes it. `Video.seconds` is the time spent inside `step()`, summed."""
        from ...engine import Video
        if self.closed:
            raise RuntimeError("this session is closed; call video() before close()")
        frames = None
        if self.decode == "block" and self._frames:
            frames = torch.cat(self._frames).numpy()
        elif self.decode == "video" and self._block:
            video_to_uint8 = _longlive("utils.inference_utils").video_to_uint8
            with torch.no_grad():
                video = self.models.pipe.vae.decode_to_pixel(self.latents)
                frames = video_to_uint8((video * 0.5 + 0.5).clamp(0, 1)).numpy()
                del video
        return Video(backbone="longlive", prompt=self.prompt, seed=self.seed, blocks=self._block,
                     anchors=[a for a in self.anchors if a < self._block], attention=self._attention,
                     kv_mode=self.kv_mode, fps=FPS, latents=self.latents, frames=frames,
                     seconds=self._step_seconds if self._wall_seconds is None else self._wall_seconds,
                     block_seconds=list(self.block_seconds))

    def close(self):
        """Free the session's KV caches and its other per-video GPU memory. The latents stay."""
        if self.closed:
            return
        self.closed = True
        for name in ("_target_kv", "_drafter_kv", "_target_ca", "_drafter_ca", "_noise", "_cond", "_feat_map"):
            setattr(self, name, None)
        self._block_latents, self._frames = {}, []
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


class _EngineBackend:
    """stridear.engine's LongLive backend. Videos are generated by a LongLiveSession; with STRIDEAR_LONGLIVE_PATCHED=1
    in the environment, `generate` uses LongLiveStrideAR (upstream's pipeline, patched) instead, the path it was
    checked against."""

    def __init__(self, weights, attention=None):
        self.models = Models(weights, attention=attention)
        self.attention = self.models.attention
        self._patched = None                    # a LongLiveStrideAR, built only if the patched path is asked for

    def session(self, prompt, anchors, blocks, seed, k=None, kv_mode="shared", decode="block"):
        return LongLiveSession(self.models, prompt, anchors, blocks, seed, kv_mode=kv_mode, decode=decode,
                               attention=self.attention)

    def generate(self, prompt, anchors, blocks, seed, block_callback=None, kv_mode="shared", decode=True):
        from ...engine import Video
        if kv_mode not in ("shared", "replay", "window"):
            raise ValueError(f"kv_mode={kv_mode!r}; choose shared, replay or window")
        if os.environ.get("STRIDEAR_LONGLIVE_PATCHED") == "1":
            if self._patched is None:
                self._patched = LongLiveStrideAR(self.models)
            self._patched.kv_mode = kv_mode
            t = time.perf_counter()
            latents, frames, block_seconds = self._patched.generate(prompt, anchors, blocks, seed, decode=decode,
                                                                    block_callback=block_callback)
            seconds = time.perf_counter() - t
            return Video(backbone="longlive", prompt=prompt, seed=seed, blocks=blocks, anchors=sorted(anchors),
                         attention=self.attention, kv_mode=kv_mode, fps=FPS, latents=latents, frames=frames,
                         seconds=seconds, block_seconds=block_seconds)
        # the wall clock around everything, as before: prompt encoding, every block, and the whole-video decode
        t = time.perf_counter()
        session = self.session(prompt, anchors, blocks, seed, kv_mode=kv_mode, decode="video" if decode else False)
        try:
            while (block := session.step()) is not None:
                if block_callback is not None:
                    block_callback(block)
            video = session.video()
            return dataclasses.replace(video, seconds=time.perf_counter() - t)
        finally:
            session.close()
