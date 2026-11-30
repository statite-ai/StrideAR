# SPDX-License-Identifier: Apache-2.0
"""One generated block, as a host sees it."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Block:
    """Passed to `block_callback` as each block finishes, and returned by a session's `step()`."""
    index: int          # 0-based position in the video
    is_target: bool     # True: the target generated it; False: the drafter did
    seconds: float      # the block's generation time, as its backbone measures it
    _frames: object = field(default=None, repr=False, compare=False)
    decode_seconds: float | None = None     # LongLive, when a session decodes the block; not part of `seconds`

    @property
    def frames(self):
        """The block's frames, uint8 [n, H, W, 3], where the backbone has them per block (a Krea session's `step()`);
        otherwise None. They are converted to uint8 on first read, so the conversion is not in any block's time."""
        f = self._frames
        if callable(f):
            f = f()
            object.__setattr__(self, "_frames", f)
        return f
