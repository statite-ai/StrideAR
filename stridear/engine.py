# SPDX-License-Identifier: Apache-2.0
"""One interface over the three backbones.

    from stridear import engine
    e = engine.load("krea", "weights")
    v = e.generate("a fox running through snow", k=7, seconds=26.6)      # a Video
    v.frames, v.fps, v.seconds, v.latent_sha256()

`load` takes what decides which models are in memory and where; `generate` takes what decides the video. The decoding
loops are the backbones' own (`stridear.backbones.<name>.session`): this module only calls them, so a video
made here has the same latents as one made through those classes directly.

Several sessions can be open on one Krea or LongLive engine and take turns calling `step()`: each video's latents are
bit for bit those of that video generated alone (tests/test_interleave_krea.py, tests/test_interleave_longlive.py), for
sessions at the same resolution and context length, which is every session this module makes. Each open session holds
its own KV caches on the GPU (Krea about 9.4 GiB; LongLive one cache per session, two with kv_mode "replay" or
"window"), so `close()` a session, or use it in a `with` block, when its video is done. Calls are not thread-safe: one
`step()` at a time.

LongLive videos, `generate` included, are made by `LongLiveSession`, which patches nothing on LongLive's pipeline.
`LongLiveStrideAR`, which patches it, is unchanged and still what `wrap()` and the ComfyUI node use; a session and
that patched path must not run at the same time on one set of models.
"""
from __future__ import annotations

import hashlib
import importlib
import time
from dataclasses import dataclass

from .block import Block
from .schedule import uniform_k
from .video import blocks_for_seconds, fps

BACKBONES = ("krea", "longlive", "helios")
_MODULES = {name: f"stridear.backbones.{name}.session" for name in BACKBONES}

__all__ = ["BACKBONES", "Block", "Engine", "Session", "Video", "latent_sha256", "load"]


def latent_sha256(latents):
    """SHA-256 of the latents' bytes: the hash `stridear-benchmark` prints and checks."""
    import torch
    t = latents.detach().cpu().contiguous()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class Video:
    backbone: str
    prompt: str
    seed: int
    blocks: int                    # blocks generated (a Krea input video can make it fewer than asked for)
    anchors: list                  # the blocks the target generated
    attention: str | None          # attention kernel: "fa2", "fa3" or "fa4"; None on Helios, which does not select one
    kv_mode: str | None            # LongLive only
    fps: int
    latents: object                # torch.Tensor, in the backbone's own shape
    frames: object                 # numpy uint8 [N, H, W, 3]; None for LongLive with decode=False
    seconds: float                 # see Engine.generate and Session.video
    block_seconds: list            # per block, as the backbone measures a block (see Block.seconds)

    def latent_sha256(self):
        return latent_sha256(self.latents)


class Session:
    """A video generated one block at a time (Krea and LongLive).

        with e.session(prompt, k=7, blocks=36) as s:
            while (block := s.step()) is not None:
                show(block.frames)
            video = s.video()
    """
    blocks: int          # the video's block count
    anchors: list        # the target's blocks
    latents: object      # the latents generated so far

    def step(self) -> Block | None:
        """Generate the next block. Returns None when the video is finished."""
        raise NotImplementedError

    def video(self) -> Video:
        """The video generated so far (call it after the last `step()` for the whole video, and before `close()`).
        `Video.seconds` is the time spent inside `step()`, summed. `Engine.generate` reports its own wall clock
        instead, which also holds what happens between the steps (the loop itself, and a `block_callback`)."""
        raise NotImplementedError

    def close(self):
        """Free the session's KV caches and its other per-video GPU memory. A `Video` already returned stays valid."""
        raise NotImplementedError

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Engine:
    """A loaded backbone. Make one with `load`."""

    def __init__(self, backbone, backend):
        self.backbone = backbone
        self.fps = fps(backbone)
        self._backend = backend

    @property
    def attention(self):
        """The attention kernel in use ("fa2", "fa3", "fa4"); None on Helios."""
        return self._backend.attention

    @property
    def models(self):
        """The backbone's own loaded object (`model_krea.Models`, `model_longlive.Models`, `HeliosStrideAR`)."""
        return self._backend.models

    def blocks_for_seconds(self, seconds):
        return blocks_for_seconds(self.backbone, seconds)

    def encode_prompts(self, prompts):
        """Krea: prompt embeddings computed once, to pass to `generate(..., prompt_embeds=...)`."""
        if not hasattr(self._backend, "encode_prompts"):
            raise NotImplementedError(f"encode_prompts() is Krea only; {self.backbone} encodes its prompts itself")
        return self._backend.encode_prompts(prompts)

    def _plan(self, k, anchors, blocks, seconds):
        if (blocks is None) == (seconds is None):
            raise TypeError("give the video length as blocks=... or seconds=..., one of the two")
        if (k is None) == (anchors is None):
            raise TypeError("give the target's blocks as k=... or anchors=..., one of the two")
        blocks = self.blocks_for_seconds(seconds) if blocks is None else int(blocks)
        if blocks < 1:
            raise ValueError(f"blocks={blocks}: a video has at least 1 block")
        if anchors is None:
            return blocks, uniform_k(k, blocks)
        anchors = sorted({int(a) for a in anchors})
        if anchors and not (0 <= anchors[0] and anchors[-1] < blocks):
            raise ValueError(f"anchors {anchors} outside 0..{blocks - 1}")
        return blocks, anchors

    def generate(self, prompt, *, k=None, anchors=None, blocks=None, seconds=None, seed=42, block_callback=None,
                 **options) -> Video:
        """Generate one video.

        k or anchors      the target generates k evenly spread blocks (`uniform_k`), or exactly the blocks in `anchors`
                          (an empty list drafts every block; every block makes a target-only video)
        blocks or seconds the length; seconds are rounded to whole blocks
        seed              default 42, as the command line
        block_callback    called with a `Block` as each block finishes; raising from it stops the video
        options           krea: prompt_embeds, steps=5, start_image, input_video, strength=0.8
                          longlive: kv_mode="shared", decode=True

        `Video.seconds` is the wall clock around the generation, measured where the command line has always measured
        it. Krea: from the first block to the last, after the session is set up (prompt encoding, cache allocation and
        reading an input video or start image are not in it; each block's VAE decode and the copy of its frames to the
        CPU are). Helios and LongLive: the whole call of the backbone's generate (LongLive's includes the VAE decode
        unless decode=False).
        """
        blocks, anchors = self._plan(k, anchors, blocks, seconds)
        if hasattr(self._backend, "generate"):      # the backbone keeps its own clock (Helios, LongLive)
            return self._backend.generate(prompt, anchors, blocks, seed, block_callback=block_callback, **options)
        session = self._backend.session(prompt, anchors, blocks, seed, k=k, **options)
        try:
            t = time.perf_counter()
            while (block := session.step()) is not None:
                if block_callback is not None:
                    block_callback(block)
            session._wall_seconds = time.perf_counter() - t
            return session.video()
        finally:
            session.close()

    def session(self, prompt, *, k=None, anchors=None, blocks=None, seconds=None, seed=42, **options) -> Session:
        """A `Session` for the video `generate` would make with the same arguments (Krea and LongLive).
        LongLive also takes decode="block" (the default: each step decodes its block), "video" or False."""
        if not hasattr(self._backend, "session"):
            raise NotImplementedError(f"session() is for Krea and LongLive; {self.backbone} is whole-video only for now: "
                                      f"use generate(), with block_callback to follow its blocks")
        blocks, anchors = self._plan(k, anchors, blocks, seconds)
        return self._backend.session(prompt, anchors, blocks, seed, k=k, **options)


def load(backbone, weights, *, attention=None, prompts=None, **options) -> Engine:
    """Load a backbone from its weights folder (see `stridear download`).

    attention   krea, longlive: the attention kernel ("fa2", "fa3", "fa4"); default: the best one for this GPU
    prompts     helios: every prompt this engine will generate (required; its text encoder is freed after encoding them)
    options     krea: transformer_device="cuda", text_encoder_device="cuda", timestep_shift=5.0 (as `model_krea.Models`),
                      text_encoder=None (None: loaded the first time a prompt needs it; True: loaded now; False: never,
                      every prompt then needs prompt_embeds or to be a built-in example)
    """
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; choose one of: {', '.join(BACKBONES)}")
    kw = dict(options, attention=attention)
    if prompts is not None:
        kw["prompts"] = list(prompts)
    return Engine(backbone, importlib.import_module(_MODULES[backbone])._EngineBackend(weights, **kw))
