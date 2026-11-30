# SPDX-License-Identifier: Apache-2.0
"""LongLiveSession on the real models: against LongLiveStrideAR (the patched pipeline) and the benchmark's reference
hashes, interleaved sessions against solo, per-block decode against whole-video decode, memory and timing.

    STRIDEAR_LONGLIVE_WEIGHTS=weights python tests/test_interleave_longlive.py      # prints the report
    STRIDEAR_LONGLIVE_WEIGHTS=weights pytest tests/test_interleave_longlive.py

The sessions run with gradients enabled in the process (the DiT's RoPE path depends on the gradient mode, and
`Models` switches gradients off at load); the patched path runs as it always has, with them off.
STRIDEAR_LONGLIVE_ORDER=patched-first runs one patched video before the first session; the default runs the first
session on freshly loaded models, with LongLiveStrideAR never constructed. STRIDEAR_LONGLIVE_QUICK=1 stops after the
comparison with the references and the patched path.
With STRIDEAR_LONGLIVE_WEIGHTS=fake (or fake-cuda) the same run uses the stand-in models of longlive_fakes.py: a
rehearsal of this file's bookkeeping, on the CPU (or on any GPU).
"""
import os
import sys
import time

import pytest

WEIGHTS = os.environ.get("STRIDEAR_LONGLIVE_WEIGHTS")
ORDER = os.environ.get("STRIDEAR_LONGLIVE_ORDER", "session-first")
pytestmark = pytest.mark.skipif(not WEIGHTS, reason="set STRIDEAR_LONGLIVE_WEIGHTS to a LongLive weights folder (needs a GPU)")


def run(log=print):
    import numpy as np
    import torch
    from stridear import benchmark as B, engine, uniform_k
    from stridear.backbones.longlive import session as S

    fake = WEIGHTS in ("fake", "fake-cuda")
    if fake:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import longlive_fakes
        e = longlive_fakes.fake_engine("cuda" if WEIGHTS == "fake-cuda" else "cpu")
        if not torch.cuda.is_available():
            torch.cuda.synchronize = lambda *a, **k: None
        short, long = 8, 10
        is_reference = False
    else:
        from stridear import attention
        e = engine.load("longlive", WEIGHTS)
        env = attention.describe()
        is_reference = env["attention"] == "fa3" and env["compute_capability"].startswith("9.")
        log(f"{env['gpu']}, attention {env['attention']}, torch {env['versions']['torch']}; reference hashes apply: {is_reference}")
        short, long = 12, 24
    models, cuda = e.models, e.models.device.type == "cuda"
    P = B.LONGLIVE_PROMPTS
    results = {}
    # name -> prompt index, schedule (k, or "target"/"drafter"), blocks, kv_mode
    V = {"a": (1, 2, long, "shared"), "b": (2, 2, long, "shared"), "c": (4, 5, long, "shared"), "d": (5, 7, short, "shared"),
         "t": (6, "target", short, "shared"), "r": (1, 2, long, "replay"), "w": (2, 2, long, "window"), "r5": (4, 5, short, "replay"),
         "w7": (5, 2, short, "window")}

    def anchors(name):
        _, k, blocks, _ = V[name]
        return list(range(blocks)) if k == "target" else [] if k == "drafter" else uniform_k(k, blocks)

    def sync():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def mem():
        return torch.cuda.memory_allocated() / 2**30 if cuda else 0.0

    def patched(name):
        """LongLiveStrideAR, as it has always run: gradients off."""
        i, _, blocks, mode = V[name]
        with torch.no_grad():
            if e._backend._patched is None:
                e._backend._patched = S.LongLiveStrideAR(models)
            e._backend._patched.kv_mode = mode
            latents, _, _ = e._backend._patched.generate(P[i], anchors(name), blocks, B.SEED, decode=False)
        return engine.latent_sha256(latents)

    def open_(name, decode=False):
        i, _, blocks, mode = V[name]
        torch.set_grad_enabled(True)
        return e.session(P[i], anchors=anchors(name), blocks=blocks, seed=B.SEED, kv_mode=mode, decode=decode)

    def solo_session(name):
        with open_(name) as s:
            while s.step() is not None:
                pass
            return s.video().latent_sha256()

    def reference(name):
        i, k, blocks, mode = V[name]
        key = (blocks, {"target": -1, "drafter": 0}.get(k, k), i)
        return B.LONGLIVE_REFERENCE.get(key) if is_reference and mode == "shared" else None

    base = mem()
    log(f"order: {ORDER}; GPU memory with the models loaded and nothing else: {base:.2f} GiB; LongLiveStrideAR constructed: {e._backend._patched is not None}")
    if ORDER == "patched-first":
        first_patched = patched("a")
        log(f"one patched video first (a): {first_patched[:12]}")

    # 1. every video alone through a session, against the reference (shared) and the patched path (all)
    solo = {}
    for name in V:
        solo[name] = solo_session(name)
        ref = reference(name)
        if ref is not None:
            results[f"session {name} vs reference"] = solo[name] == ref
        if name == "a" and ORDER != "patched-first":
            results["first session ran before LongLiveStrideAR was ever constructed"] = e._backend._patched is None
        i, k, blocks, mode = V[name]
        log(f"solo {name}: prompt {i} {k if isinstance(k, str) else 'k=' + str(k)} {blocks} blocks {mode}: "
            f"{'reference ' + ('MATCH' if solo[name] == ref else 'MISMATCH') if ref else 'no reference'}  {solo[name][:12]}")
    for name in V:                                          # the oracle, after sessions have run on these models
        same = patched(name) == solo[name]
        results[f"session {name} vs patched path"] = same
        log(f"patched path {name} ({V[name][3]}): {'MATCH' if same else 'MISMATCH'} with the session")
    # The patched path keeps its caches on the pipeline between videos (two KV caches, and a third for the drafter
    # after a replay or window video: about 29 GiB). Free them, or a replay session does not fit next to them on 80 GB.
    held_by_patched = mem()
    models.pipe.clear_cache()
    e._backend._patched.drafter_kv = None
    if cuda:
        torch.cuda.empty_cache()
    log(f"GPU memory the patched path was holding in caches after its videos: {held_by_patched - mem():.2f} GiB (freed before going on)")
    for name in ("a", "r"):                                 # and a session again, after the patched path has run
        same = solo_session(name) == solo[name]
        results[f"session {name} after the patched path"] = same
        log(f"session {name} after the patched path: {'MATCH' if same else 'MISMATCH'}")

    if os.environ.get("STRIDEAR_LONGLIVE_QUICK") == "1":    # the second order: references and the patched path only
        return results

    # 2. interleaving
    def fail_inside_step(s):
        drafter = models.drafter

        def boom(*a, **kw):
            raise RuntimeError("injected failure inside step()")
        drafter.forward = boom
        try:
            s.step()
            raised = False
        except RuntimeError as x:
            raised = "injected failure" in str(x)
        finally:
            del drafter.forward
        s.close()
        return raised

    def interleave(case, names, turns=None, close_at=None, fail_at=None):
        turns, close_at, fail_at = turns or {}, close_at or {}, fail_at or {}
        t0 = sync()
        sessions = {n: open_(n) for n in names}
        live, order, gone, first, raised = dict(sessions), [], {}, {}, None
        while live:
            for n in list(live):
                for _ in range(turns.get(n, 1)):
                    s = live[n]
                    if close_at.get(n) == s._block:
                        gone[n] = s.latents.clone()
                        s.close()
                        del live[n]
                        break
                    if fail_at.get(n) == s._block:
                        raised = fail_inside_step(s)
                        gone[n] = None
                        del live[n]
                        break
                    if s.step() is None:
                        del live[n]
                        break
                    first.setdefault(n, sync() - t0)
                    order.append(n)
        seconds = sync() - t0
        ok, parts = True, []
        for n in names:
            if n not in gone:
                same = sessions[n].video().latent_sha256() == solo[n]
                sessions[n].close()
                ok &= same
                parts.append(f"{n} {'MATCH' if same else 'MISMATCH'}")
        if raised is not None:
            ok &= raised
            parts.append(f"injected exception reached the caller: {raised}")
        results[case] = ok
        log(f"{case}: {' '.join(parts)} vs solo; {len(order)} steps, first turns {''.join(x[0] for x in order[:12])}...; {seconds:.1f} s")
        return seconds, gone, first

    t_inter, _, first_inter = interleave("two sessions, different prompts, strict alternation", ["a", "b"])
    interleave("two sessions, different k and lengths", ["a", "d"])
    interleave("uneven turns (two steps of c for each step of b)", ["c", "b"], turns={"c": 2})
    interleave("three sessions at once", ["a", "b", "c"])
    interleave("a shared and a replay session together", ["a", "r"])
    interleave("a shared and a window session together", ["b", "w"])
    _, gone, _ = interleave("one session closed mid-video (a closed before block 5), b runs to the end", ["b", "a"], close_at={"a": 5})
    interleave("an exception inside a's step at block 3 (a drafted block), b runs to the end", ["b", "a"], fail_at={"a": 3})
    with open_("a") as s:
        for _ in range(5):
            s.step()
        same = bool((s.latents == gone["a"]).all())
    results["closed session's 5 blocks equal the solo video's first 5"] = same
    log(f"closed session's 5 blocks equal the solo video's first 5: {same}")

    # 3. cancel through generate(), then the next video
    class Stop(Exception):
        pass

    def cancel(block):
        if block.index == 3:
            raise Stop
    torch.set_grad_enabled(True)
    try:
        e.generate(P[1], k=2, blocks=long, seed=B.SEED, decode=False, block_callback=cancel)
        cancelled = False
    except Stop:
        cancelled = True
    nxt = e.generate(P[1], k=2, blocks=long, seed=B.SEED, decode=False).latent_sha256() == solo["a"]
    results["cancel from block_callback reaches the caller, and the next video matches"] = cancelled and nxt
    log(f"cancel: the callback's exception reached the caller: {cancelled}; next video vs solo: {'MATCH' if nxt else 'MISMATCH'}")

    # 4. time: the same two videos one after the other
    t0, first_seq = sync(), {}
    for n in ("a", "b"):
        with open_(n) as s:
            while s.step() is not None:
                first_seq.setdefault(n, sync() - t0)
    t_seq = sync() - t0
    log(f"time for videos a and b (latents only): interleaved {t_inter:.1f} s; one after the other {t_seq:.1f} s ({t_inter / t_seq:.3f}x)")
    log(f"time to first block: interleaved a {first_inter['a']:.2f} s, b {first_inter['b']:.2f} s; one after the other a {first_seq['a']:.2f} s, b {first_seq['b']:.2f} s")

    # 5. decoding: whole video (as generate) against per block (as a stepped session)
    def peak_of(fn):
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        out = fn()
        return out, (torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0)

    def whole():
        t0 = sync()
        v = e.generate(P[1], k=2, blocks=long, seed=B.SEED)
        return v, sync() - t0

    def stepped_decode():
        t0, blocks, first_frames = sync(), [], None
        with open_("a", decode="block") as s:
            while (b := s.step()) is not None:
                if first_frames is None:
                    _ = b.frames
                    first_frames = sync() - t0
                blocks.append(b)
            v = s.video()
        return v, blocks, first_frames, sync() - t0

    (v_whole, t_whole), peak_whole = peak_of(whole)
    (v_step, blocks, first_frames, t_step), peak_step = peak_of(stepped_decode)
    results["generate() latents equal the session's"] = v_whole.latent_sha256() == solo["a"] == v_step.latent_sha256()
    diff = int(np.abs(v_step.frames.astype(np.int16) - v_whole.frames.astype(np.int16)).max()) if v_step.frames.shape == v_whole.frames.shape else -1
    differing = float((v_step.frames != v_whole.frames).mean()) if diff >= 0 else 1.0
    results["per-block frames have the whole-video decode's shape"] = diff >= 0
    counts = [b.frames.shape[0] for b in blocks]
    log(f"decode, {long} blocks: whole-video {v_whole.frames.shape} in {t_whole:.1f} s total; per block {v_step.frames.shape} in {t_step:.1f} s total; "
        f"frames per block {counts[0]} then {counts[1]}; max |difference| {diff} of 255, {100 * differing:.4f}% of values differ")
    d = [b.decode_seconds for b in blocks]
    log(f"per-block decode: first block {d[0]:.2f} s, others mean {sum(d[1:]) / len(d[1:]):.2f} s (min {min(d[1:]):.2f}, max {max(d[1:]):.2f}); "
        f"diffusion per block mean {sum(b.seconds for b in blocks) / len(blocks):.2f} s; time to first frames {first_frames:.2f} s")
    log(f"GPU memory peak: whole-video decode {peak_whole:.1f} GiB; per-block decode {peak_step:.1f} GiB")
    del v_whole, v_step, blocks

    if cuda:                                                 # the same per-block decode on a second CUDA stream
        stream = torch.cuda.Stream()
        t0, first_frames, pending = sync(), None, None
        with open_("a") as s:
            while True:
                b = s.step()
                if b is None:
                    break
                done = torch.cuda.Event()
                done.record()
                if pending is not None:
                    pending.synchronize()
                with torch.cuda.stream(stream), torch.no_grad():
                    stream.wait_event(done)
                    s._decode_block(s.latents[:, -s.nfpb:])
                pending = torch.cuda.Event()
                pending.record(stream)
                if first_frames is None:
                    pending.synchronize()
                    first_frames = sync() - t0
            stream.synchronize()
        log(f"per-block decode on a second CUDA stream (measurement only): {sync() - t0:.1f} s total, first frames after {first_frames:.2f} s")

    # 6. memory per open session
    if cuda:
        torch.cuda.empty_cache()
    s = None
    base, held, opened = mem(), [], []
    for n in ("a", "b", "c"):
        opened.append(open_(n))
        held.append(mem() - base)
    opened.pop().close()
    opened.append(open_("r"))
    replay = mem() - base - held[1]
    for s in opened:
        s.close()
    left = mem() - base
    del opened, s
    if cuda:
        torch.cuda.empty_cache()
    gone = mem() - base
    with open_("d", decode="block") as s:
        before = mem()
        s.step()
        decode_cache = mem() - before
    log(f"GPU memory: models {base:.2f} GiB; shared sessions open: 1 +{held[0]:.2f}, 2 +{held[1]:.2f}, 3 +{held[2]:.2f} GiB; a replay session +{replay:.2f} GiB; "
        f"after closing all +{left:.3f} GiB (their latents); after dropping them +{gone:.3f} GiB; a session's VAE decode cache and first block's latents +{decode_cache:.2f} GiB")
    results["close() frees the sessions' caches"] = (not cuda) or (left < 1.0 and abs(gone) < 0.05)
    results["gradients are still enabled for the caller"] = torch.is_grad_enabled()
    return results


def test_longlive_sessions():
    results = run()
    assert all(results.values()), [k for k, v in results.items() if not v]


if __name__ == "__main__":
    out = run(lambda *a: print("LLSESSION", *a, flush=True))
    print("LLSESSION", "ALL PASS" if all(out.values()) else "FAILED: " + "; ".join(k for k, v in out.items() if not v), flush=True)
