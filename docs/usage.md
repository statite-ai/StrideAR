# Usage

## Options

```bash
stridear generate --prompt "A spacecraft flying above Mars" --seconds 10 --k 2 --out mars.mp4
stridear generate --example cat --out cat.mp4      # a curated prompt with its paper settings
stridear examples                                  # list the curated prompts
```

`stridear generate --help` lists every option.

<p align="center"><img src="../assets/demo.webp" width="832" alt="Four StrideAR videos on Krea Realtime 14B: a tabby cat in a garden, two dogs in a neon city, a tropical fish on a reef, a singer on a stage"></p>
<p align="center"><sub>StrideAR on Krea Realtime 14B at k = 7: the first 8 s of four 26.6 s videos (<code>stridear generate --example cat</code>,
<code>dogs</code>, <code>fish</code>, <code>singer</code>).</sub></p>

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
