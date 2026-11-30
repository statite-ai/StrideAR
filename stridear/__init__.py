# SPDX-License-Identifier: Apache-2.0
"""StrideAR: distributed target blocks for fast autoregressive video generation."""
from .block import Block
from .schedule import max_draft_run, uniform_k
from .video import blocks_for_seconds, frames_for_blocks

__version__ = "0.4.0"
__all__ = ["Block", "uniform_k", "max_draft_run", "blocks_for_seconds", "frames_for_blocks", "__version__"]
