# Python

## Use from Python

For programs that host StrideAR (the [ComfyUI node](https://github.com/statite-ai/ComfyUI-StrideAR) uses exactly this).
These names are the supported interface and stay importable from these paths; everything else may move.

```python
import stridear                                   # stridear.__version__
from stridear import uniform_k, blocks_for_seconds
from stridear.model_krea import Models, StrideARSession

models = Models("weights")                        # may be called again with another folder
blocks = blocks_for_seconds("krea", 26.6)         # 36
embeds = models.encode_prompts([prompt])[prompt]
session = StrideARSession(models, prompt, seed=42, num_blocks=blocks, anchors=uniform_k(7, blocks),
                          prompt_embeds=embeds, frame_callback=on_frames)   # on_frames(pixels, cuda_event) per block
for _ in range(blocks):
    session.generate_block()
latents = session.all_latents
```

`Models(weights, timestep_shift=5.0, attention=None, text_encoder=True, transformer_device="cuda",
text_encoder_device="cuda")` holds `target`, `drafter`, `text_encoder`, `vae_encoder` and `vae_decoder`. With
`transformer_device="cpu"` the two transformers are loaded into RAM and never occupy GPU memory while loading; with
`text_encoder_device="cpu"` the text encoder is in RAM by the time the transformers load. A host that passes `"cpu"`
moves each model to the GPU while it runs. The weights are the same either way, so the latents are too.

LongLive:

```python
from stridear.model_longlive import Models, LongLiveStrideAR

engine = LongLiveStrideAR(Models("weights"))      # kv_mode="shared"
blocks = blocks_for_seconds("longlive", 31.9)     # 24
latents, frames, block_seconds = engine.generate(prompt, uniform_k(2, blocks), blocks, seed=42,
                                                 block_callback=on_block)   # on_block(block), optional
```

`frames` is uint8 `[N, 704, 1280, 3]` at 24 fps. `block_callback` is called as each block finishes, with a
`stridear.Block`: `index`, `is_target` (the target generated it) and `seconds`. Raising from it stops the video.

One interface over the three backbones (`stridear.engine`):

```python
from stridear import engine

e = engine.load("krea", "weights")                # or "longlive"; "helios" also needs prompts=[...]
video = e.generate(prompt, k=7, seconds=26.6)     # seed=42; blocks=36 instead of seconds; anchors=[...] instead of k
video.frames, video.fps, video.seconds, video.block_seconds, video.latent_sha256()

with e.session(prompt, k=7, blocks=36) as session:        # Krea: one block at a time
    while (block := session.step()) is not None:          # a stridear.Block; block.frames is uint8 [n, 480, 832, 3]
        ...
    video = session.video()
```

`load` takes what decides which models are in memory (`attention`; Krea: `transformer_device`, `text_encoder_device`,
`text_encoder`), `generate` what decides the video (Krea: `prompt_embeds`, `steps`, `start_image`, `input_video`,
`strength`; LongLive: `kv_mode`, `decode`; all three: `block_callback`). The latents are the same as through the
classes above, which the engine calls. Krea's text encoder is loaded the first time a prompt needs it. `video.seconds`
from `generate` is the wall clock the command line prints; from a stepped session it is the time spent inside `step()`.
Helios generates whole videos only for now (`session()` raises). Several sessions can be open on one Krea or LongLive
engine and take turns calling `step()`; each video is bit for bit the one generated alone (same resolution and context
length). Each open session holds its own KV caches on the GPU until it is closed. A LongLive session decodes each block
as it goes (`decode="block"`, 29 frames then 32 per block; `Block.decode_seconds` is the time that took), or the whole
video at the end (`decode="video"`), or not at all (`decode=False`). Do not run a LongLive session at the same time as
`LongLiveStrideAR.generate` or a host inside `wrap()` on the same models.

## The backbone classes directly

```python
from stridear.model_krea import Models, StrideARSession
from stridear.schedule import uniform_k

models = Models("weights")
session = StrideARSession(models, "A papercraft coral reef", seed=42, num_blocks=36, anchors=uniform_k(7, 36))
latents = session.generate()
```

```python
from stridear.model_longlive import Models, LongLiveStrideAR
from stridear.schedule import uniform_k

engine = LongLiveStrideAR(Models("weights-longlive"), kv_mode="shared")
latents, frames, block_seconds = engine.generate("A papercraft coral reef", uniform_k(2, 24), num_blocks=24, seed=42)
```

```python
from stridear.model_helios import HeliosStrideAR
from stridear.schedule import uniform_k

model = HeliosStrideAR("weights-helios", prompts=["A papercraft coral reef"])
latents, frames, chunk_seconds = model.generate("A papercraft coral reef", uniform_k(7, 36), num_chunks=36, seed=42)
```
