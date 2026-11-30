# Install

StrideAR runs on three backbones:

| Backbone | Target | Drafter |
|---|---|---|
| `krea` | [Krea Realtime 14B](https://huggingface.co/krea/krea-realtime-video) | [Self-Forcing](https://github.com/guandeh17/Self-Forcing) 1.3B |
| `helios` | [Helios-Base 14B](https://huggingface.co/BestWishYsh/Helios-Base) | [Helios-Distilled 14B](https://huggingface.co/BestWishYsh/Helios-Distilled) |
| `longlive` | [LongLive-2.0 5B](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B), 4 steps | the same model with NVIDIA's [2-step DMD LoRA](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S2) merged (`model_te.pt`, BF16) |

Needs one NVIDIA data-centre GPU, a CUDA 12.8 driver and Python 3.11: Hopper (H100 80GB, H200 141GB) for all
backbones, or Blackwell (B200) for Krea Realtime. LongLive-2.0 also runs on an A100 80GB, below real time (see
[LongLive-2.0 5B results](results.md)). The install and the commands are the same on each. Nothing has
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

This project was first released as SpecAR. The old `specar` command, `import specar` and `SPECAR_ATTENTION` still work.
