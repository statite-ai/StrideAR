# SPDX-License-Identifier: Apache-2.0
"""One generated block, as a host sees it."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Block:
    """Passed to `block_callback` as each block finishes."""
    index: int          # 0-based position in the video
    is_target: bool     # True: the target generated it; False: the drafter did
    seconds: float      # the block's generation time
