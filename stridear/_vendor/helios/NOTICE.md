# Vendored Helios code

The files in the `helios/` folder are copied unchanged from [PKU-YuanGroup/Helios](https://github.com/PKU-YuanGroup/Helios)
at commit `f1a8aadd7c42df29968b9ed73b5c3bc6ae2980c4`, under the Apache-2.0 license (`LICENSE.txt` in this folder).
Only the files StrideAR imports are included.

The code is imported as `stridear._vendor.helios.helios`. Helios imports its own modules with relative imports, so
`tools/namespace_vendor.py` rewrites nothing here; it only adds the empty `__init__.py` in this folder.
