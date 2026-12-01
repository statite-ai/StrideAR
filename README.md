<h1 align="center">StrideAR</h1>

<p align="center"><b>A fast inference engine for autoregressive video generation, with outputs you can verify bit for bit.</b></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/install.md">Install</a> ·
  <a href="docs/python.md">Python API</a> ·
  <a href="docs/results.md">Results</a> ·
  <a href="https://statite.ai/stridear/stridear.pdf">Paper</a> ·
  <a href="https://statite.ai/stridear/">Project page</a> ·
  <a href="https://github.com/statite-ai/ComfyUI-StrideAR">ComfyUI</a>
</p>

<p align="center"><img src="assets/race.webp" width="1248" alt="Speed race on Krea Realtime 14B: target-only generation finishes in 87.6 s, SDVG in 56.8 s, StrideAR at k = 2 in 32.8 s (2.67x faster)"></p>
<p align="center"><sub>Krea Realtime 14B on one H100, same prompt and seed, each video playing as fast as it is generated (shown at 3&times; speed).
StrideAR finishes in 32.8 s against 87.6 s for the model alone.</sub></p>

StrideAR lets a small model generate most of a video and brings in the large model for only `k` blocks, spaced evenly
from start to end. You pick `k`; lower is faster, higher stays closer to the large model.

## Highlights

- **Faster.** 10.5&times; on Helios 14B, 2.67&times; on Krea Realtime 14B and 1.59&times; on LongLive-2.0, on one GPU.
- **Verifiable.** One command checks that your install reproduces our reference videos bit for bit: 12 on Krea, 50 on LongLive, 2 on Helios.
- **Several videos on one GPU.** Sessions take turns block by block, and each video is bit-identical to the one generated alone. A second viewer sees a first block in 3.6 s, not 30 s.
- **Streams while it generates.** Frames arrive block by block: the first after 1.9 s on Krea Realtime and 3.2 s on LongLive-2.0.
- **One API for three models.** `load` and `generate` cover Krea Realtime, LongLive-2.0 and Helios; `session` steps Krea Realtime and LongLive-2.0 block by block.

## Quick start

You need one NVIDIA GPU with 80 GB (H100 or H200), Python 3.11 and about 45 GB of free disk.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install "stridear[krea] @ git+https://github.com/statite-ai/StrideAR"
stridear download --backbone krea
stridear generate --example dogs --k 2 --out dogs.mp4
```

That writes `dogs.mp4`, a 26.6 s video at 832&times;480 from the prompt in the race above. On an H100 the last command
takes about a minute the first time, model loading included; 36 s of that is generation.

**Check your install:**

```bash
stridear-benchmark --backbone krea --k 2
```

Four lines ending in `MATCH` mean your latents are bit-identical to the ones behind the paper's results
(checked on an H100; other GPU families report times and hashes without a verdict). It takes about four minutes.

**Your own prompt:**

```bash
stridear generate --prompt "A spacecraft flying above Mars" --seconds 10 --k 2 --out mars.mp4
```

The check and your own prompts need an 11 GB text encoder, downloaded once the first time either runs.
The built-in examples (`stridear examples`) don't need it.

Other models, other GPUs and every option: [docs/install.md](docs/install.md) and [docs/usage.md](docs/usage.md).

## Models

| Model | Large and small model | Speedup at k = 2 | Quality kept | Backend license | Download |
|---|---|---|---|---|---|
| Helios 14B | Helios-Base and Helios-Distilled | 10.54&times; (2911.5 s to 276.2 s) | 97.6% | Apache-2.0 | 138 GB |
| Krea Realtime 14B | Krea Realtime 14B and Self-Forcing 1.3B | 2.67&times; (87.6 s to 32.8 s) | 99.0% | CC BY-NC-SA 4.0, non-commercial | 35 GB |
| LongLive-2.0 5B | 4-step and 2-step LongLive-2.0 | 1.59&times; (24.6 to 39.0 fps) | 98.2% | Apache-2.0 | 52 GB |

All on one H100. "Quality kept" is the Restricted VBench Quality-6 score as a share of the large model's.
Helios and Krea: end-to-end latency over 150 prompts, Table 1 of the [paper](https://statite.ai/stridear/stridear.pdf);
on the paper's second metric, VisionReward, k = 2 keeps 82% on Helios and 96% on Krea, and a higher k closes the gap.
LongLive: diffusion speed on a 32 s video over five prompts; all schedules and the A100 numbers are in
[docs/results.md](docs/results.md).

## Python

```python
from stridear import engine

e = engine.load("krea", "weights")                       # or "longlive"
video = e.generate("A spacecraft flying above Mars", k=2, seconds=10)
video.frames, video.fps, video.latent_sha256()

with e.session("A spacecraft flying above Mars", k=2, seconds=10) as session:
    while (block := session.step()) is not None:         # one block at a time
        show(block.frames)
```

Full reference, including Helios and the options for hosts such as ComfyUI: [docs/python.md](docs/python.md).

## Several videos on one GPU

Open more than one session on a loaded engine and let them take turns calling `step()`. Measured on one H100:

| | Krea Realtime 14B | LongLive-2.0 5B |
|---|---|---|
| Each video against the same video generated alone | bit-identical | bit-identical |
| First block of a second video, taking turns | 3.6 s | 2.7 s |
| First block of a second video, waiting its turn | 30 s | 22 s |
| GPU memory per open session | 9.4 GiB | 10.3 GiB |
| Sessions tested at once on 80 GB | 3 | 3 |

Total time is the same either way; what changes is that nobody waits in a queue. Helios generates whole videos only for now.

## News

- **2026-11-30** · 0.6.0: LongLive-2.0 sessions. Step, stream and interleave on the Apache-2.0 backbone.
- **2026-11-30** · 0.5.0: one engine API for all three models; interleaved Krea sessions.
- **2026-11-29** · LongLive-2.0 runs on a single A100 80 GB.

All releases: [github.com/statite-ai/StrideAR/releases](https://github.com/statite-ai/StrideAR/releases).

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

StrideAR's own code and the Helios and LongLive backends are Apache-2.0. The Krea Realtime backend is adapted from
Krea's code and is CC BY-NC-SA 4.0, which allows non-commercial use only. These are code licenses. Model weights carry
their own licenses on Hugging Face: the LongLive-2.0 weights are under the NVIDIA Open Model License, the others are
tagged Apache-2.0. File-by-file details and the weights table: [docs/licenses.md](docs/licenses.md).

StrideAR was first released as SpecAR; the `specar` command and `import specar` still work.
