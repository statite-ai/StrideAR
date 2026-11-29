# Vendored LongLive code

The files in this folder are the inference part of [NVlabs/LongLive](https://github.com/NVlabs/LongLive)
`LongLive2.0/`, at the commit in `UPSTREAM_COMMIT`, under the Apache-2.0 license (`LICENSE` in this folder).
`README.upstream.md` is LongLive's own README.

One change from upstream: the code is imported as `stridear._vendor.longlive.<module>` instead of by bare top-level
names, so `tools/namespace_vendor.py` rewrites the module path of every import of LongLive's own top-level modules
(`pipeline`, `utils`, `model`, `wan_5b`): `from utils.config import ...` becomes
`from stridear._vendor.longlive.utils.config import ...`. That is 71 import lines in 16 files; nothing else on those
lines changes. The script also adds the empty `__init__.py` in this folder.
