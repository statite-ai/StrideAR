# StrideAR

StrideAR speeds up block-autoregressive video generation by letting a small drafter generate most blocks and the
large target generate k blocks spread evenly over the video. This repository runs StrideAR on three backbones:

| Backbone | Target | Drafter |
|---|---|---|
| `krea` | [Krea Realtime 14B](https://huggingface.co/krea/krea-realtime-video) | [Self-Forcing](https://github.com/guandeh17/Self-Forcing) 1.3B |
| `helios` | [Helios-Base 14B](https://huggingface.co/BestWishYsh/Helios-Base) | [Helios-Distilled 14B](https://huggingface.co/BestWishYsh/Helios-Distilled) |
| `longlive` | [LongLive-2.0 5B](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B), 4 steps | the same model with NVIDIA's [2-step DMD LoRA](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S2) merged (`model_te.pt`, BF16) |

<p align="center"><img src="assets/race.webp" width="1248" alt="Speed race on Krea Realtime 14B: target-only generation finishes in 87.6 s, SDVG in 56.8 s, StrideAR at k = 2 in 32.8 s (2.67x faster)"></p>
<p align="center"><sub>Krea Realtime 14B on one H100, same prompt and seed. Each video plays as fast as its method generates it,
block by block; generation time is shown at 3&times; speed. StrideAR (k = 2) finishes in 32.8 s, 2.67&times; faster than
target-only generation (87.6 s); SDVG at the same target budget takes 56.8 s. Latencies from Table 1 of the paper.</sub></p>

Paper: *StrideAR: Strided Target Blocks for Fast Autoregressive Video Generation*, Hudeifa Hassan, Statite.

Project page: [statite.ai/stridear](https://statite.ai/stridear/) · Paper: [PDF](https://statite.ai/stridear/stridear.pdf) · Earlier preprint: [PDF](https://statite.ai/stridear/specar.pdf) · ComfyUI: [ComfyUI-StrideAR](https://github.com/statite-ai/ComfyUI-StrideAR)

This project was first released as SpecAR. The old `specar` command, `import specar` and `SPECAR_ATTENTION` still work.

## Quick start

Needs one NVIDIA data-centre GPU, a CUDA 12.8 driver and Python 3.11: Hopper (H100 80GB, H200 141GB) for all
backbones, or Blackwell (B200) for Krea Realtime. LongLive-2.0 also runs on an A100 80GB, below real time (see
[LongLive-2.0 5B results](#longlive-20-5b-results)). The install and the commands are the same on each. Nothing has
to be compiled: StrideAR picks the attention kernel for the GPU when it starts, FlashAttention 3 on Hopper (fetched
prebuilt from the Hugging Face kernel hub on first use) and FlashAttention 4 on Blackwell (installed with the
package). On an A100, LongLive-2.0 falls back to FlashAttention 2, also installed with the package. All weights are public.
On a shared cloud machine, log in to Hugging Face first (`hf auth login`, a free account is enough): anonymous
downloads from shared IPs are often rate-limited.

**Krea Realtime 14B** (about 35 GB download; on an H100 the generate command below takes under a minute in all, model
loading included. The 11 GB text encoder downloads the first time you use your own prompt, or now with `stridear download --backbone krea --all`)

```bash
git clone https://github.com/statite-ai/StrideAR && cd StrideAR
python3.11 -m venv .venv-krea && source .venv-krea/bin/activate
pip install ".[krea]"
stridear download --backbone krea
stridear generate --backbone krea --prompt "A papercraft coral reef full of colorful fish" --k 2 --out reef.mp4
```

**Helios 14B** (about 138 GB download for the two models on disk, about 66 GB of GPU memory while generating; a 74 s
video generates in under 5 minutes on an H100 at k = 2, after about 1 minute of model loading)

```bash
git clone https://github.com/statite-ai/StrideAR && cd StrideAR
python3.11 -m venv .venv-helios && source .venv-helios/bin/activate
pip install ".[helios]"
stridear download --backbone helios
stridear generate --backbone helios --prompt "A papercraft coral reef full of colorful fish" --k 2 --out reef.mp4
```

**LongLive-2.0 5B** (about 52 GB download; a 32 s 1280x704 video generates in about 20 s of diffusion plus 37 s of VAE
decoding on an H100 at k = 2, after about 2 minutes of model loading; 66 GB of GPU memory, 74 GB on an A100)

```bash
git clone https://github.com/statite-ai/StrideAR && cd StrideAR
python3.11 -m venv .venv-longlive && source .venv-longlive/bin/activate
pip install ".[longlive]"
stridear download --backbone longlive
stridear generate --backbone longlive --prompt "A papercraft coral reef full of colorful fish" --k 2 --out reef.mp4
```

Each backbone pins the library versions its reference outputs were produced with, so keep one environment per
backbone.

## Options

```bash
stridear generate --prompt "A spacecraft flying above Mars" --seconds 10 --k 2 --out mars.mp4
stridear generate --example cat --out cat.mp4      # a curated prompt with its paper settings
stridear examples                                  # list the curated prompts
```

`stridear generate --help` lists every option.

<p align="center"><img src="assets/demo.webp" width="832" alt="Four StrideAR videos on Krea Realtime 14B: a tabby cat in a garden, two dogs in a neon city, a tropical fish on a reef, a singer on a stage"></p>
<p align="center"><sub>StrideAR on Krea Realtime 14B at k = 7: the first 8 s of four 26.6 s videos (<code>stridear generate --example cat</code>,
<code>dogs</code>, <code>fish</code>, <code>singer</code>).</sub></p>

## From Python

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

## Check your setup

```bash
stridear-benchmark --backbone krea --weights weights                     # k = 2, 7, 9; four prompts
stridear-benchmark --backbone helios --weights weights-helios            # k = 7; two prompts, about 11 min each
stridear-benchmark --backbone longlive --weights weights-longlive        # target-only, k = 2, 5, 7, drafter-only; 16 s and 32 s
```

The benchmark prints the generation time of each video and, on a Hopper GPU with FlashAttention 3 and 5 steps,
compares its latents bit for bit with the reference latents behind the paper's results. A mismatch there usually
means different library versions. On other GPUs and attention kernels it reports times and latent hashes without a
verdict. `--json` records the GPU, library versions, attention kernel and settings with the results. The times it prints are generation time only; the latencies in the paper also include session setup and
frame decoding.

## Results

**LongLive-2.0 5B**, one H100 80GB, 1280x704 at 24 fps: StrideAR at k = 2 generates a 32 s video at 39.0 diffusion fps
against 24.6 for the 4-step model alone (1.59x) at 98.2% of its VBench Quality-6. All schedules, the A100 numbers and
the per-run files are in [docs/results/longlive](docs/results/longlive/README.md).

## Citation

```bibtex
@misc{hassan2026stridear,
  title  = {StrideAR: Strided Target Blocks for Fast Autoregressive Video Generation},
  author = {Hassan, Hudeifa},
  year   = {2026},
  note   = {Preprint},
  url    = {https://statite.ai/stridear/}
}
```

## License

StrideAR's own code (`stridear/schedule.py`, `stridear/attention.py`, `stridear/cli.py`, `stridear/benchmark.py`,
`stridear/engine.py`, `stridear/block.py`, `stridear/video.py`, `stridear/weights.py`, `stridear/backbones/helios/`,
`stridear/backbones/longlive/`, `stridear/model_helios.py`, `stridear/model_longlive.py`) is
Apache-2.0 (`LICENSE`), as is `tools/namespace_vendor.py`. `stridear/_vendor/helios/` is copied unchanged from
[Helios](https://github.com/PKU-YuanGroup/Helios) (Apache-2.0, `stridear/_vendor/helios/LICENSE.txt`), and
`stridear/_vendor/longlive/` is the inference part of [LongLive](https://github.com/NVlabs/LongLive) `LongLive2.0/`
(Apache-2.0, `stridear/_vendor/longlive/LICENSE`; the source commit is in `UPSTREAM_COMMIT`).

The Krea Realtime backend (`stridear/backbones/krea/`, re-exported by `stridear/model_krea.py`) is adapted from Krea's code, and `stridear/_vendor/krea/` is copied
from it; both are CC BY-NC-SA 4.0 (`stridear/_vendor/krea/LICENSE.md`), which allows non-commercial use only.

The vendored code is imported as `stridear._vendor.<backbone>.<module>`. To make that work,
`tools/namespace_vendor.py` rewrites the imports of each upstream's own top-level modules to that path (10 import
lines in the Krea code, 71 in LongLive, none in Helios) and adds empty `__init__.py` files; re-run it after an
upstream bump. Each `NOTICE.md` (`stridear/_vendor/<backbone>/NOTICE.md`) gives the source commit and every change
made.

Model weights carry their own licenses on Hugging Face.
