# Licenses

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

## Model weights

The licenses above cover code. The weights are not part of this repository; `stridear download` fetches them from
Hugging Face, and each repository there states its own license (as read on 2026-12-01):

| Backbone | Hugging Face repository | License stated on its model card |
|---|---|---|
| LongLive | [Efficient-Large-Model/LongLive-2.0-5B](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B) (target) | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |
| LongLive | [Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S2](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S2) (drafter) | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |
| LongLive | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) (VAE, text encoder) | Apache-2.0 |
| Krea | [krea/krea-realtime-video](https://huggingface.co/krea/krea-realtime-video) (target) | Apache-2.0 |
| Krea | [gdhe17/Self-Forcing](https://huggingface.co/gdhe17/Self-Forcing) (drafter) | Apache-2.0 |
| Krea | [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B), [Wan-AI/Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) (VAE, text encoder, configs) | Apache-2.0 |
| Helios | [BestWishYsh/Helios-Base](https://huggingface.co/BestWishYsh/Helios-Base), [BestWishYsh/Helios-Distilled](https://huggingface.co/BestWishYsh/Helios-Distilled) | Apache-2.0 |

So the LongLive backend's code is Apache-2.0 but its LongLive weights are under the NVIDIA Open Model License, and
the Krea Realtime weights are tagged Apache-2.0 while the Krea backend's code, which is needed to run them here, is
CC BY-NC-SA 4.0 (non-commercial).
