# SPDX-License-Identifier: Apache-2.0
"""Video arithmetic (blocks, frames, seconds, per backbone) and the mp4 writer."""
FPS = 16             # Krea and Helios
LONGLIVE_FPS = 24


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


def write_mp4(frames, path, fps=16):
    """Write uint8 frames [N, H, W, 3] as H.264; returns the frame count."""
    import imageio
    imageio.mimwrite(path, list(frames), fps=fps, codec="libx264", quality=7)
    return len(frames)
