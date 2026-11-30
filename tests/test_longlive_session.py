# SPDX-License-Identifier: Apache-2.0
"""LongLiveSession against LongLiveStrideAR (upstream's pipeline, patched), on stand-in models: no GPU, no weights.
See longlive_fakes.py for what is real and what is fake. The real models are checked by the reference hashes
(stridear-benchmark) and by tests/test_interleave_longlive.py."""
import os
import sys
import warnings

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("omegaconf")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import longlive_fakes as F  # noqa: E402
from stridear import uniform_k  # noqa: E402
from stridear.backbones.longlive import session as S  # noqa: E402
from stridear.engine import latent_sha256  # noqa: E402

H, PROMPT, SEED = 10, "a fox in snow", 7
SCHEDULES = {"k2": uniform_k(2, H), "k5": uniform_k(5, H), "target": list(range(H)), "drafter": []}


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    before = torch.is_grad_enabled()
    yield
    torch.set_grad_enabled(before)


def patched(models, anchors, mode="shared", prompt=PROMPT, seed=SEED, blocks=H, decode=False):
    """The oracle. Gradients off for the process, as model_longlive.Models leaves them."""
    with torch.no_grad():
        old = S.LongLiveStrideAR(models, kv_mode=mode)
        latents, frames, _ = old.generate(prompt, anchors, blocks, seed, decode=decode)
    return latent_sha256(latents), frames, [old.counts[b] for b in range(blocks)]


def stepped(models, anchors, mode="shared", prompt=PROMPT, seed=SEED, blocks=H, decode=False):
    """The session, with gradients enabled in the process."""
    torch.set_grad_enabled(True)
    with S.LongLiveSession(models, prompt, anchors, blocks, seed, kv_mode=mode, decode=decode) as s:
        while s.step() is not None:
            pass
        v = s.video()
        counts = [s.counts[b] for b in range(blocks)]
    assert torch.is_grad_enabled()
    return latent_sha256(v.latents), v.frames, counts


@pytest.mark.parametrize("mode", ["shared", "replay", "window"])
def test_session_matches_the_patched_path(mode):
    m = F.fake_models()
    for name, anchors in SCHEDULES.items():
        want, _, want_counts = patched(m, anchors, mode)
        got, _, got_counts = stepped(m, anchors, mode)
        assert got == want, (mode, name)
        assert got_counts == want_counts, (mode, name)


def test_the_stand_in_models_tell_the_kv_modes_and_schedules_apart():
    m = F.fake_models()
    hashes = {(mode, name): stepped(m, anchors, mode)[0] for mode in ("shared", "replay", "window")
              for name, anchors in SCHEDULES.items()}
    assert len({hashes[("shared", n)] for n in SCHEDULES}) == 4                # every schedule differs
    assert hashes[("shared", "k2")] != hashes[("replay", "k2")]                # the target sees different caches
    assert hashes[("replay", "k2")] != hashes[("window", "k2")]                # a gap of 4 blocks exceeds the window of 3
    assert hashes[("shared", "target")] == hashes[("replay", "target")] == hashes[("window", "target")]


def test_both_orders_session_first_and_after_the_patched_path():
    oracle = patched(F.fake_models(), SCHEDULES["k2"])[0]
    m = F.fake_models()                                    # fresh models, LongLiveStrideAR never constructed
    assert stepped(m, SCHEDULES["k2"])[0] == oracle
    assert patched(m, SCHEDULES["k2"])[0] == oracle                 # the patched path after a session
    assert stepped(m, SCHEDULES["k2"])[0] == oracle                 # a session after the patched path
    assert patched(m, SCHEDULES["k5"], "replay")[0] == stepped(m, SCHEDULES["k5"], "replay")[0]


def _dit_state(models):
    out = []
    for w in (models.target, models.drafter):
        d = w.model
        out.append((d.local_attn_size, d.num_frame_per_block, d.rope_temporal_offset, d.use_relative_rope,
                    [(b.max_attention_size, b.sink_size, b.global_sink_size) for b in d.blocks]))
    return out


def test_settings_are_in_force_during_a_step_and_restored_after_it(monkeypatch):
    m = F.fake_models()
    before = _dit_state(m)
    want = stepped(m, SCHEDULES["k2"])[0]
    assert _dit_state(m) == before                                  # restored, on the target and on the drafter
    monkeypatch.setattr(S._DitSettings, "__enter__", lambda self: setattr(self, "saved", []))
    assert stepped(m, SCHEDULES["k2"])[0] != want                   # without them the video is a different one


def test_the_session_does_not_depend_on_the_process_gradient_setting():
    m = F.fake_models()
    want = stepped(m, SCHEDULES["k2"])[0]                           # gradients enabled
    with torch.no_grad():
        with S.LongLiveSession(m, PROMPT, SCHEDULES["k2"], H, SEED, decode=False) as s:
            while s.step() is not None:
                pass
            assert latent_sha256(s.video().latents) == want


def test_interleaved_sessions_match_solo():
    m = F.fake_models()
    jobs = {"a": ("a fox in snow", SCHEDULES["k2"], "shared", 10), "b": ("a reef", SCHEDULES["k5"], "shared", 10),
            "c": ("a cat", uniform_k(2, 6), "replay", 6), "d": ("a fox in snow", SCHEDULES["k2"], "window", 10)}
    solo = {n: stepped(m, a, mode, prompt=p, blocks=h)[0] for n, (p, a, mode, h) in jobs.items()}

    def interleave(names, turns=None, close_at=None, fail_at=None):
        torch.set_grad_enabled(True)
        live = {n: S.LongLiveSession(m, jobs[n][0], jobs[n][1], jobs[n][3], SEED, kv_mode=jobs[n][2], decode=False) for n in names}
        sessions, gone = dict(live), set()
        while live:
            for n in list(live):
                for _ in range((turns or {}).get(n, 1)):
                    s = live[n]
                    if (close_at or {}).get(n) == s._block:
                        s.close(); gone.add(n); del live[n]
                        break
                    if (fail_at or {}).get(n) == s._block:
                        before = _dit_state(m)

                        def boom(*a, **k):
                            raise RuntimeError("injected")
                        m.drafter.forward = boom
                        try:
                            with pytest.raises(RuntimeError, match="injected"):
                                s.step()
                        finally:
                            del m.drafter.forward
                        assert _dit_state(m) == before          # the settings were restored on the way out
                        s.close(); gone.add(n); del live[n]
                        break
                    if s.step() is None:
                        del live[n]
                        break
        for n in names:
            if n not in gone:
                assert latent_sha256(sessions[n].video().latents) == solo[n], (names, n)
                sessions[n].close()

    interleave(["a", "b"])
    interleave(["a", "c"])                                      # different lengths and kv modes
    interleave(["a", "b"], turns={"a": 2})
    interleave(["a", "b", "d"])
    interleave(["b", "a"], close_at={"a": 4})
    interleave(["b", "a"], fail_at={"a": 3})                    # block 3 is drafted: its first forward raises


def test_block_decode_against_whole_video_decode():
    m = F.fake_models()
    blocks = 3
    _, whole, _ = stepped(m, [0], blocks=blocks, decode="video")
    _, old_frames, _ = patched(m, [0], blocks=blocks, decode=True)
    assert (whole == old_frames).all()                          # generate()'s frames are the patched path's
    torch.set_grad_enabled(True)
    with S.LongLiveSession(m, PROMPT, [0], blocks, SEED, decode="block") as s:
        seen = []
        while (b := s.step()) is not None:
            seen.append(b)
        per_block = s.video().frames
    assert [b.frames.shape[0] for b in seen] == [29, 32, 32] and seen[0].frames.dtype.name == "uint8"
    assert all(b.decode_seconds is not None and b.decode_seconds >= 0 for b in seen)
    assert per_block.shape == whole.shape
    diff = int(abs(per_block.astype("int16") - whole.astype("int16")).max())
    print("max |per-block - whole-video| on the stand-in VAE:", diff)
    assert diff <= 1
    assert not hasattr(m.pipe.vae.model, "_feat_map") or all(x is None for x in m.pipe.vae.model._feat_map)


def test_dropped_branches_are_refused_and_diagnostic_variables_only_warn(monkeypatch):
    m = F.fake_models()
    for attr, value, word in (("guidance_scale", 3.0, "guidance"), ("quantize_kv", True, "quantisation"),
                              ("independent_first_frame", True, "independent_first_frame"),
                              ("shot_clean_recache", True, "shot_clean_recache"), ("streaming_vae", True, "VAE"),
                              ("use_relative_rope", True, "RoPE"), ("sample_solver", "dpm++", "solver")):
        old = getattr(m.pipe, attr)
        setattr(m.pipe, attr, value)
        with pytest.raises(NotImplementedError, match=word):
            S.LongLiveSession(m, PROMPT, [0], 2, SEED)
        setattr(m.pipe, attr, old)
    with pytest.raises(ValueError, match="scene cut"):
        S.LongLiveSession(m, "The scene transitions. A fox.", [0], 2, SEED)
    with pytest.raises(ValueError, match="kv_mode"):
        S.LongLiveSession(m, PROMPT, [0], 2, SEED, kv_mode="fast")
    with pytest.raises(ValueError, match="decode"):
        S.LongLiveSession(m, PROMPT, [0], 2, SEED, decode=True)
    want = stepped(m, [0], blocks=2)[0]
    monkeypatch.setenv("LLV2_TIME", "1")
    monkeypatch.setattr(S, "_warned_env", False)
    with pytest.warns(UserWarning, match="ignores LLV2_TIME"):
        assert stepped(m, [0], blocks=2)[0] == want
    with warnings.catch_warnings():
        warnings.simplefilter("error")                          # once only
        assert stepped(m, [0], blocks=2)[0] == want


def test_close_frees_the_session_and_stops_it():
    m = F.fake_models()
    s = S.LongLiveSession(m, PROMPT, [0], 3, SEED, decode=False)
    s.step()
    latents = s.video().latents
    s.close()
    s.close()
    assert s._target_kv is None and s._drafter_kv is None and s._noise is None and s._target_ca is None
    assert latents.shape[1] == 8                                # the latents generated so far stay
    with pytest.raises(RuntimeError, match="closed"):
        s.step()
    with pytest.raises(RuntimeError, match="closed"):
        s.video()


def test_engine_generate_and_session_on_longlive(monkeypatch):
    from stridear import Block
    e = F.fake_engine()
    m = e.models
    want = patched(m, uniform_k(2, 6), blocks=6, decode=True)
    assert e._backend._patched is None
    seen = []
    v = e.generate(PROMPT, k=2, blocks=6, seed=SEED, block_callback=seen.append)
    assert v.latent_sha256() == want[0] and (v.frames == want[1]).all() and e._backend._patched is None
    assert [(b.index, b.is_target, b.decode_seconds) for b in seen] == [(i, i in (0, 3), None) for i in range(6)]
    assert all(type(b) is Block and b.frames is None for b in seen) and v.seconds >= sum(v.block_seconds)
    assert (v.backbone, v.blocks, v.anchors, v.kv_mode, v.fps) == ("longlive", 6, [0, 3], "shared", 24)
    assert e.generate(PROMPT, k=2, blocks=6, seed=SEED, decode=False).frames is None

    class Stop(Exception):
        pass

    def cancel(b):
        if b.index == 2:
            raise Stop
    with pytest.raises(Stop):
        e.generate(PROMPT, k=2, blocks=6, seed=SEED, block_callback=cancel)
    assert e.generate(PROMPT, k=2, blocks=6, seed=SEED, decode=False).latent_sha256() == want[0]     # the next video

    with e.session(PROMPT, k=2, blocks=6, seed=SEED) as s:      # decode="block" by default
        blocks = []
        while (b := s.step()) is not None:
            blocks.append(b)
        w = s.video()
    assert w.latent_sha256() == want[0] and sum(b.frames.shape[0] for b in blocks) == w.frames.shape[0] == 189
    assert all(b.decode_seconds is not None for b in blocks)

    monkeypatch.setenv("STRIDEAR_LONGLIVE_PATCHED", "1")        # the old path stays reachable through the engine
    with torch.no_grad():
        assert e.generate(PROMPT, k=2, blocks=6, seed=SEED, decode=False).latent_sha256() == want[0]
    assert e._backend._patched is not None
