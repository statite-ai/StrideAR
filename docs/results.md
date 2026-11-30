# Results

## LongLive-2.0 5B

StrideAR on LongLive-2.0 5B: the 4-step generator is the target, the same model with NVIDIA's 2-step DMD LoRA merged is
the drafter. Every run here is 1280x704 at 24 fps, BF16, seed 42, shared KV cache. In the files, runs labelled `specar`
are StrideAR under its earlier name.

The per-run files behind the tables are in [longlive-results.zip](https://github.com/statite-ai/StrideAR/releases/download/v0.5.0/longlive-results.zip), attached to the v0.5.0 release. They are
not in the repository.

### H100

One H100 80GB, FlashAttention 3. Diffusion frames per second
(VAE decoding excluded; the Wan2.2 VAE decodes at about 0.86x real time on an H100 on top of this), mean over the
prompts; the spread across the five prompts, (fastest - slowest) / mean, is under 0.6% in every cell (0.23% to 0.58%).

| | 16 s video (12 blocks) | 32 s video (24 blocks) |
|---|---:|---:|
| LongLive-2.0, 4 steps (target only) | 25.2 fps | 24.6 fps |
| StrideAR k = 2 | 38.0 fps (1.51x) | 39.0 fps (1.59x) |
| StrideAR k = 5 | 33.0 fps (1.31x) | 36.1 fps (1.47x) |
| StrideAR k = 7 | 30.2 fps (1.20x) | 34.4 fps (1.40x) |
| 2-step model alone (drafter only) | 41.7 fps (1.66x) | 40.9 fps (1.66x) |

The 2-step model costs 3 forwards per block (2 steps and LongLive's clean pass that writes the block into the KV
cache) against 5 for the 4-step model, so 1.66x is the ceiling for any schedule on this pair; StrideAR at k = 2 reaches
96% of it on 32 s videos.

Quality, Restricted VBench Quality-6 (the paper's metric, 0-100), same prompts and seed, both lengths:

| | 16 s video | 32 s video |
|---|---:|---:|
| target only | 81.85 | 81.00 |
| StrideAR k = 2 | 81.16 (99.2%) | 79.55 (98.2%) |
| StrideAR k = 5 | 81.38 (99.4%) | 80.36 (99.2%) |
| StrideAR k = 7 | 81.32 (99.4%) | 81.58 (100.7%) |
| drafter only | 79.83 (97.5%) | 79.79 (98.5%) |

### A100

On one A100 80GB (FlashAttention 2, same settings, prompts and seed) the speedups are the same and the speeds are
about 2.7x lower, so nothing runs in real time. The Wan2.2 VAE decodes at about 0.33x real time there. A 32 s video
peaks at 74 GB of GPU memory and a 16 s video at 64 GB; longer videos have not been tested on this GPU.

| A100 80GB | 16 s video (12 blocks) | 32 s video (24 blocks) |
|---|---:|---:|
| LongLive-2.0, 4 steps (target only) | 9.2 fps | 9.0 fps |
| StrideAR k = 2 | 14.0 fps (1.52x) | 14.2 fps (1.59x) |
| StrideAR k = 5 | 12.1 fps (1.31x) | 13.2 fps (1.47x) |
| StrideAR k = 7 | 11.1 fps (1.20x) | 12.5 fps (1.40x) |
| 2-step model alone (drafter only) | 15.3 fps (1.66x) | 14.9 fps (1.66x) |

| A100 80GB, Quality-6 | 16 s video | 32 s video |
|---|---:|---:|
| target only | 81.04 | 80.29 |
| StrideAR k = 2 | 80.89 (99.8%) | 79.22 (98.7%) |
| StrideAR k = 5 | 81.36 (100.4%) | 79.62 (99.2%) |
| StrideAR k = 7 | 81.15 (100.1%) | 80.06 (99.7%) |
| drafter only | 81.33 (100.4%) | 78.23 (97.4%) |

### Reproduce

```bash
stridear-benchmark --backbone longlive --weights weights-longlive --json speed_runs.json
```

This generates the 50 videos of a speed table (five prompts; target-only, k = 2, 5, 7 and drafter-only; 12 and 24
blocks; seed 42) and prints each one's diffusion seconds and fps. On a Hopper GPU with FlashAttention 3 it also
compares each video's latents bit for bit with the 50 reference hashes in `stridear/benchmark.py` and prints `MATCH` or
`MISMATCH`; on other GPUs and attention kernels it prints the hashes without a verdict. `--json` writes the per-run
file; `a100/speed_runs.json` in the zip is that output.

The benchmark does not reproduce the quality tables. The VBench and VisionReward scoring scripts are not in this
repository yet.

### Files

[longlive-results.zip](https://github.com/statite-ai/StrideAR/releases/download/v0.5.0/longlive-results.zip) unpacks to two folders, `h100/` and `a100/`, with the 13 files below.

`h100/` (runs of 2026-11-07, five prompts unless noted):

| File | What it is |
|---|---|
| `speed.json` | The file behind the H100 speed table above. `summary` holds, per video length and schedule, the mean, minimum and maximum diffusion fps over the five prompts and the speedup over target-only; `runs` holds the 50 runs it was computed from. |
| `speed_runs.json` | The same 50 runs as the `runs` list of `speed.json`, without each run's `video` path. No field differs otherwise. |
| `speed_replay_runs.json` | 40 runs on 20 prompts with separate KV caches (`replay`: the target re-encodes every drafted block), k = 2 and k = 5, 32 s videos. `forwards` counts the target's and drafter's forward passes. |
| `vbench16_scores.json`, `vbench32_scores.json` | Per-video VBench scores for the 16 s and 32 s videos, the files behind the H100 quality table. |
| `vr16.json`, `vr32.json` | Per-video VisionReward scores for the same 16 s and 32 s videos. |
| `vr20.json` | VisionReward for 100 further 32 s videos: 20 prompts, five schedules. |
| `vr_replay.json` | VisionReward for the 40 `replay` videos. |

`a100/` (added 2026-11-29, the same five prompts):

| File | What it is |
|---|---|
| `speed_runs.json` | Output of `stridear-benchmark --backbone longlive --json`: the environment, the settings and 50 runs, the file behind the A100 speed table. `k` is -1 for target-only and 0 for drafter-only. |
| `generate_runs.json` | The 50 videos generated for scoring: frames, diffusion seconds, total seconds including the VAE decode, and peak GPU memory. |
| `vbench16_scores.json`, `vbench32_scores.json` | Per-video VBench scores, the files behind the A100 quality table. |

### Metrics

- **Diffusion fps** (`fps`): video frames divided by diffusion seconds (`diffusion_s`, `diffusion_seconds`), with every block timed on a synchronised GPU. VAE decoding is not in it; `vae_s` and `total_s` record it separately.
- **Speedup**: a schedule's mean fps over target-only's at the same length.
- **Quality-6** (`quality6`): VBench Restricted Quality-6, the paper's metric: one score per video from the six dimensions in the score files (subject consistency, background consistency, motion smoothness, dynamic degree, aesthetic quality, imaging quality). The tables show the mean over the five prompts times 100, and its ratio to target-only.
- **VisionReward** (`vr_full`, `vr_2h`): the paper's second judge. Each score is computed on 24 frames: the mean, over VisionReward's video questions, of the answer (+1 for yes, -1 for no) times the question's weight. `vr_full` takes the 24 frames evenly spaced over the whole video. `vr_2h` takes them evenly spaced over the second half, from the middle frame to the last one.
- **`sha256`**: SHA-256 of the video's latents. The H100 speed files and the benchmark compute it over different bytes; see the notes below.

### Notes on the recorded metadata

- `h100/speed.json` says `"resolution": "1280x720"`. The runs were 1280x704: LongLive's inference configuration sets 1280x704, the latents of those runs were 44 x 80 (16 pixels per latent), and a video from them is 1280x704. The label was a fixed string in the script that wrote the file.
- The latent hashes in `h100/speed.json` and `h100/speed_runs.json` are not the reference hashes in `stridear-benchmark` (none of the 50 is equal), although the latents are the same. The script of 2026-11-07 hashed the latents after casting them to float32; `stridear-benchmark` hashes the tensor's own BF16 bytes. Six of those videos regenerated on an H100 on 2026-11-30 gave the file's hash when hashed the first way and the benchmark's reference when hashed the second way, six of six.
