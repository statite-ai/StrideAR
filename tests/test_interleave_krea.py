# SPDX-License-Identifier: Apache-2.0
"""Several Krea sessions on one loaded engine take turns calling step(); each video's latents must be bit-identical
to that video generated alone. Needs a GPU and the Krea weights:

    STRIDEAR_KREA_WEIGHTS=weights python tests/test_interleave_krea.py      # prints the report
    STRIDEAR_KREA_WEIGHTS=weights pytest tests/test_interleave_krea.py

The benchmark's reference hashes apply on Hopper + FlashAttention 3; on other GPUs only the solo comparison is made.
"""
import os
import time

import pytest

WEIGHTS = os.environ.get("STRIDEAR_KREA_WEIGHTS")
pytestmark = pytest.mark.skipif(not WEIGHTS, reason="set STRIDEAR_KREA_WEIGHTS to a Krea weights folder (needs a GPU)")

# (name) -> prompt index in the benchmark, k, blocks
VIDEOS = {"a": (1, 2, 36), "b": (2, 2, 36), "c": (2, 7, 36), "d": (4, 2, 36), "e": (5, 9, 36), "f": (4, 7, 36),
          "short": (5, 7, 24), "image": (5, 2, 12)}       # "image" starts from a frame of video a


def run(log=print):
    import torch
    from stridear import attention, benchmark as B, engine
    assert torch.is_grad_enabled()
    e = engine.load("krea", WEIGHTS)
    grad_after_load = torch.is_grad_enabled()
    env = attention.describe()
    is_reference = env["attention"] == "fa3" and env["compute_capability"].startswith("9.")
    log(f"{env['gpu']}, attention {env['attention']}, torch {env['versions']['torch']}; reference hashes apply: {is_reference}")
    results, solo, start_image = {}, {}, {}

    def open_(name):
        i, k, blocks = VIDEOS[name]
        return e.session(B.PROMPTS[i], k=k, blocks=blocks, seed=B.SEED, **(start_image if name == "image" else {}))

    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    def finish(s, keep_frame=False):
        v = s.video()
        h = v.latent_sha256()
        if keep_frame:
            from PIL import Image
            start_image["start_image"] = Image.fromarray(v.frames[100])
        s.close()
        return h

    # every video alone (also the warm-up), and against the reference where there is one
    e.generate(B.PROMPTS[1], k=2, blocks=4, seed=B.SEED)
    for name, (i, k, blocks) in VIDEOS.items():
        s = open_(name)
        while s.step() is not None:
            pass
        solo[name] = finish(s, keep_frame=name == "a")
        ref = B.REFERENCE.get((k, i)) if is_reference and blocks == B.BLOCKS else None
        results[f"solo {name}"] = ref is None or solo[name] == ref
        log(f"solo {name}: prompt {i} k={k} {blocks} blocks{', from a start image' if name == 'image' else ''}: "
            f"{'reference ' + ('MATCH' if solo[name] == ref else 'MISMATCH') if ref else 'no reference'}  {solo[name][:12]}")

    def _fail_inside_step(s):
        """Make the drafter raise in the middle of this session's next step (its context forward, while a block mask
        is set on the shared model), then close the session. Returns what the shared models were left with."""
        drafter = e.models.drafter

        def boom(*a, **kw):
            raise RuntimeError("injected failure inside step()")

        drafter.forward = boom
        try:
            s.step()
            raised = False
        except RuntimeError as x:
            raised = "injected failure" in str(x)
        finally:
            del drafter.forward                                  # back to the class's forward
        state = dict(raised=raised, drafter_mask=drafter.model.block_mask is None, target_mask=e.models.target.model.block_mask is None)
        s.close()
        return state

    def interleave(case, names, turns=None, close_at=None, fail_at=None):
        """turns: steps each session takes per round (default 1 each). close_at: {name: block} closes that session
        before it generates that block."""
        turns, close_at, fail_at = turns or {n: 1 for n in names}, close_at or {}, fail_at or {}
        t0 = sync()
        sessions = {n: open_(n) for n in names}
        live, order, closed_prefix, first = dict(sessions), [], {}, {}
        while live:
            for n in list(live):
                for _ in range(turns[n]):
                    s = live[n]
                    if close_at.get(n) == len(s._done):
                        closed_prefix[n] = s.latents.clone()
                        s.close()
                        del live[n]
                        break
                    if fail_at.get(n) == len(s._done):
                        closed_prefix[n] = _fail_inside_step(s)
                        del live[n]
                        break
                    block = s.step()
                    if block is None:
                        del live[n]
                        break
                    first.setdefault(n, sync() - t0)
                    order.append(n)
        seconds = sync() - t0
        ok, parts = True, []
        for n in names:
            if n in closed_prefix:
                continue
            same = finish(sessions[n]) == solo[n]
            ok &= same
            parts.append(f"{n} {'MATCH' if same else 'MISMATCH'}")
        results[case] = ok
        log(f"{case}: {' '.join(parts)} vs solo; {len(order)} steps, first turns {''.join(x[0] for x in order[:12])}...; {seconds:.1f} s")
        return seconds, closed_prefix, first

    t_inter, _, first_inter = interleave("two sessions, different prompts, strict alternation", ["a", "b"])
    interleave("two sessions, k=2 and k=7, 36 and 24 blocks", ["a", "short"])
    interleave("uneven turns (two steps of d for each step of c)", ["d", "c"], turns={"d": 2, "c": 1})
    interleave("three sessions at once", ["a", "c", "e"])
    _, prefix, _ = interleave("one session closed mid-video (a closed before block 10), f runs to the end", ["f", "a"], close_at={"a": 10})
    _, failed, _ = interleave("an exception inside b's step at block 5, d runs to the end", ["d", "b"], fail_at={"b": 5})
    state = failed["b"]
    results["the injected exception reached the caller and left no block mask on the shared models"] = all(state.values())
    log(f"injected exception: reached the caller: {state['raised']}; block mask cleared on the drafter: {state['drafter_mask']}, on the target: {state['target_mask']}")
    interleave("a session with a start image and a text-only session", ["image", "a"])

    # the closed session's first 10 blocks are the solo video's first 10 blocks
    s = open_("a")
    for _ in range(10):
        s.step()
    same = bool((s.latents == prefix["a"]).all())
    s.close()
    results["closed session's 10 blocks equal the solo video's first 10"] = same
    log(f"closed session's 10 blocks equal the solo video's first 10: {same}")

    # time: the same two videos one after the other (both clocks start before the sessions are opened)
    t0, first_seq = sync(), {}
    for n in ("a", "b"):
        s = open_(n)
        while s.step() is not None:
            first_seq.setdefault(n, sync() - t0)
        s.close()
    t_seq = sync() - t0
    log(f"time for videos a and b: interleaved {t_inter:.1f} s; one after the other {t_seq:.1f} s ({t_inter / t_seq:.3f}x)")
    log(f"time to first block: interleaved a {first_inter['a']:.2f} s, b {first_inter['b']:.2f} s; one after the other a {first_seq['a']:.2f} s, b {first_seq['b']:.2f} s")

    # memory per open session
    s = None                                  # the last closed session above still holds its latents
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base, held, opened = torch.cuda.memory_allocated(), [], []
    for n in ("a", "c", "e"):
        opened.append(open_(n))
        held.append((torch.cuda.memory_allocated() - base) / 2**30)
    for s in opened:
        s.close()
    kept = sum(s._s.all_latents.numel() * s._s.all_latents.element_size() for s in opened) / 2**30   # close() keeps the latents
    left = (torch.cuda.memory_allocated() - base) / 2**30
    del opened, s
    torch.cuda.empty_cache()
    gone = (torch.cuda.memory_allocated() - base) / 2**30
    log(f"GPU memory: models {base / 2**30:.2f} GiB; with 1, 2, 3 open sessions +{held[0]:.2f}, +{held[1]:.2f}, +{held[2]:.2f} GiB; after closing all "
        f"+{left:.3f} GiB (their latents, which close() keeps: {kept:.3f} GiB); after dropping the sessions +{gone:.3f} GiB; "
        f"peak during this run {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    results["close() frees everything but the sessions' latents"] = abs(left - kept) < 0.01 and abs(gone) < 0.01
    results["gradients left enabled for the caller"] = grad_after_load and torch.is_grad_enabled()
    log(f"process-wide gradient setting after load and generation: enabled={torch.is_grad_enabled()} (left as the caller had it)")
    return results


def test_interleaved_sessions_match_solo_videos():
    results = run()
    assert all(results.values()), [k for k, v in results.items() if not v]


if __name__ == "__main__":
    out = run(lambda *a: print("INTERLEAVE", *a, flush=True))
    print("INTERLEAVE", "ALL PASS" if all(out.values()) else "FAILED: " + "; ".join(k for k, v in out.items() if not v), flush=True)
