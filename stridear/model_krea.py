# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""The Krea Realtime backbone lives in `stridear.backbones.krea` (`loader.py`, `session.py`). Every name this module had is
still importable from here."""
from .backbones.krea import loader as _loader, session as _session
from .backbones.krea.session import Models, SpecARSession, StrideARSession  # noqa: F401

globals().update({k: v for m in (_loader, _session) for k, v in vars(m).items() if not k.startswith("__")})
