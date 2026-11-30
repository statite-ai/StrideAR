# SPDX-License-Identifier: Apache-2.0
"""StrideAR: distributed target blocks for fast autoregressive video generation."""
from .block import Block
from .schedule import blocks_for_seconds, frames_for_blocks, max_draft_run, uniform_k

__version__ = "0.3.0"
__all__ = ["Block", "uniform_k", "max_draft_run", "blocks_for_seconds", "frames_for_blocks", "__version__"]
