# Vendored Krea Realtime code

The files in this folder are copied from [krea-ai/realtime-video](https://github.com/krea-ai/realtime-video)
at commit `acf4b7b4e1a3049a0e04782e751d12203334038d`, which builds on
[Self-Forcing](https://github.com/guandeh17/Self-Forcing) and [Wan 2.1](https://github.com/Wan-Video/Wan2.1).
They are licensed under CC BY-NC-SA 4.0 (`LICENSE.md` in this folder). Only the files StrideAR imports are included.

Two changes from upstream. First, the code is imported as `stridear._vendor.krea.<module>` instead of by bare
top-level names, so `tools/namespace_vendor.py` rewrites the module path of every import of Krea's own top-level
modules (`wan`, `utils`, `demo_utils`, `v2v`, `settings`): `from utils.scheduler import ...` becomes
`from stridear._vendor.krea.utils.scheduler import ...`. That is 10 import lines in `utils/wan_wrapper.py`,
`demo_utils/vae_block3.py` and `wan/modules/causal_model.py`; nothing else on those lines changes. The script also
adds the empty `__init__.py` in this folder and in `demo_utils/`.

Second, marked `StrideAR patch` in `utils/wan_wrapper.py`: the T5 text encoder is also read from
`models_t5_umt5-xxl-enc-bf16.pth`, the format published in `Wan-AI/Wan2.1-T2V-1.3B`, when no `.safetensors` file
is present. The loaded weights are the same.
