# SPDX-License-Identifier: Apache-2.0
"""The target schedule and the block / frame / seconds arithmetic. No GPU, no torch."""
import math

import pytest

from stridear import schedule, video
from stridear.schedule import max_draft_run, uniform_k


def test_uniform_k_known_schedules():
    assert uniform_k(1, 36) == [0]
    assert uniform_k(2, 36) == [0, 18]
    assert uniform_k(7, 36) == [0, 5, 10, 15, 21, 26, 31]
    assert uniform_k(9, 36) == [0, 4, 8, 12, 16, 20, 24, 28, 32]
    assert uniform_k(2, 24) == [0, 12]
    assert uniform_k(36, 36) == list(range(36))


def test_uniform_k_properties_for_every_k_and_length():
    for H in range(1, 73):
        for k in range(1, H + 1):
            a = uniform_k(k, H)
            assert len(a) == k and a[0] == 0 and a == sorted(set(a)) and a[-1] < H
            assert a == [int(j * H / k + 0.5) for j in range(k)]
            assert max_draft_run(a, H) == math.ceil((H - k) / k)       # Appendix B of the paper


def test_uniform_k_rejects_k_outside_the_video():
    for k, H in ((0, 36), (37, 36), (-1, 4)):
        with pytest.raises(ValueError):
            uniform_k(k, H)


def test_max_draft_run():
    assert max_draft_run([0, 18], 36) == 17
    assert max_draft_run([0], 36) == 35
    assert max_draft_run([0, 1, 2], 3) == 0
    assert max_draft_run([0, 3], 10) == 6          # the run after the last target block counts


def test_frames_and_seconds_per_backbone():
    assert (video.FPS, video.LONGLIVE_FPS) == (16, 24)
    assert [video.fps(b) for b in ("krea", "helios", "longlive")] == [16, 16, 24]
    assert [video.frames_for_blocks("krea", h) for h in (1, 2, 36)] == [6, 18, 426]
    assert [video.frames_for_blocks("longlive", h) for h in (1, 12, 24)] == [29, 381, 765]
    assert [video.frames_for_blocks("helios", h) for h in (1, 36)] == [33, 1185]
    assert (video.blocks_for_seconds("krea", 26.6), video.blocks_for_seconds("longlive", 31.9),
            video.blocks_for_seconds("longlive", 15.9), video.blocks_for_seconds("helios", 74)) == (36, 24, 12, 36)
    assert video.blocks_for_seconds("krea", 0) == 1
    for b in ("krea", "longlive", "helios"):
        for h in (1, 5, 36, 100):
            assert video.blocks_for_seconds(b, video.frames_for_blocks(b, h) / video.fps(b)) == h


def test_the_arithmetic_keeps_its_old_import_paths():
    import stridear
    for name in ("FPS", "LONGLIVE_FPS", "fps", "frames_for_blocks", "blocks_for_seconds"):
        assert getattr(schedule, name) is getattr(video, name)          # in schedule.py since 0.2.0
    assert stridear.blocks_for_seconds is video.blocks_for_seconds and stridear.frames_for_blocks is video.frames_for_blocks
    assert stridear.uniform_k is uniform_k and stridear.max_draft_run is max_draft_run


def test_write_mp4_passes_uint8_frames_through(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    imageio = pytest.importorskip("imageio")
    seen = {}
    monkeypatch.setattr(imageio, "mimwrite", lambda path, frames, **kw: seen.update(path=path, n=len(frames), kw=kw))
    frames = np.zeros((5, 4, 6, 3), dtype=np.uint8)
    assert video.write_mp4(frames, str(tmp_path / "a.mp4")) == 5
    assert seen == {"path": str(tmp_path / "a.mp4"), "n": 5, "kw": {"fps": 16, "codec": "libx264", "quality": 7}}
