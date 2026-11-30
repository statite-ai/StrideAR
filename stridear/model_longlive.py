# SPDX-License-Identifier: Apache-2.0
"""The LongLive-2.0 backbone lives in `stridear.backbones.longlive` (`loader.py`, `session.py`). Every name this module had is
still importable from here."""
from .backbones.longlive import loader as _loader, session as _session
from .backbones.longlive.session import LongLiveSpecAR, LongLiveStrideAR, Models  # noqa: F401

globals().update({k: v for m in (_loader, _session) for k, v in vars(m).items() if not k.startswith("__")})
