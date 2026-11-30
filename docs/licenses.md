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

Model weights carry their own licenses on Hugging Face.
