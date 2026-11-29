# SPDX-License-Identifier: Apache-2.0
"""StrideAR: distributed target blocks for fast autoregressive video generation."""
from .schedule import blocks_for_seconds, frames_for_blocks, max_draft_run, uniform_k

__version__ = "0.2.0"
__all__ = ["uniform_k", "max_draft_run", "blocks_for_seconds", "frames_for_blocks", "__version__"]
