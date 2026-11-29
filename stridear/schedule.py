# SPDX-License-Identifier: Apache-2.0
"""StrideAR target schedule: k anchors including block 0, spread as evenly as possible over H blocks.

a_j = floor(j * H / k + 1/2), j = 0..k-1. The longest draft run is ceil((H - k) / k) (Appendix B of the paper).

Also the arithmetic between blocks, frames and seconds for each backbone.
"""
FPS = 16             # Krea and Helios
LONGLIVE_FPS = 24


def uniform_k(k: int, H: int) -> list[int]:
    if not (1 <= k <= H):
        raise ValueError(f"k={k} outside 1..{H}")
    anchors = sorted({int(j * H / k + 0.5) for j in range(k)})
    if len(anchors) != k or anchors[0] != 0:
        raise ValueError(f"degenerate anchor schedule k={k} H={H}: {anchors}")
    return anchors


def max_draft_run(anchors: list[int], H: int) -> int:
    a = sorted(anchors)
    gaps = [a[i + 1] - a[i] - 1 for i in range(len(a) - 1)] + [H - 1 - a[-1]]
    return max(gaps)


def fps(backbone):
    return LONGLIVE_FPS if backbone == "longlive" else FPS


def frames_for_blocks(backbone, blocks):
    """Frames in the output video. Krea: 12 per block, minus 6 trimmed from the first block. Helios: 33 per chunk,
    trimmed to 4n + 1 as in HeliosPipeline."""
    if backbone == "helios":
        return (33 * blocks - 1) // 4 * 4 + 1
    if backbone == "longlive":
        return 32 * blocks - 3
    return 12 * blocks - 6


def blocks_for_seconds(backbone, seconds):
    """The block count whose video length is closest to the requested seconds (at least 1 block)."""
    return min(range(1, 1000), key=lambda h: abs(frames_for_blocks(backbone, h) / fps(backbone) - seconds))
