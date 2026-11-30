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
          "short": (5, 7, 24)}


def run(log=print):
    import torch
    from stridear import attention, benchmark as B, engine
    assert torch.is_grad_enabled()
    e = engine.load("krea", WEIGHTS)
    grad_after_load = torch.is_grad_enabled()
    env = attention.describe()
    is_reference = env["attention"] == "fa3" and env["compute_capability"].startswith("9.")
    log(f"{env['gpu']}, attention {env['attention']}, torch {env['versions']['torch']}; reference hashes apply: {is_reference}")
    results, solo = {}, {}

    def open_(name):
        i, k, blocks = VIDEOS[name]
        return e.session(B.PROMPTS[i], k=k, blocks=blocks, seed=B.SEED)

    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    def finish(s):
        v = s.video()
        h = v.latent_sha256()
        s.close()
        return h

    # every video alone (also the warm-up), and against the reference where there is one
    e.generate(B.PROMPTS[1], k=2, blocks=4, seed=B.SEED)
    for name, (i, k, blocks) in VIDEOS.items():
        s = open_(name)
        while s.step() is not None:
            pass
        solo[name] = finish(s)
        ref = B.REFERENCE.get((k, i)) if is_reference and blocks == B.BLOCKS else None
        results[f"solo {name}"] = ref is None or solo[name] == ref
        log(f"solo {name}: prompt {i} k={k} {blocks} blocks: {'reference ' + ('MATCH' if solo[name] == ref else 'MISMATCH') if ref else 'no reference'}  {solo[name][:12]}")

    def interleave(case, names, turns=None, close_at=None):
        """turns: steps each session takes per round (default 1 each). close_at: {name: block} closes that session
        before it generates that block."""
        turns, close_at = turns or {n: 1 for n in names}, close_at or {}
        sessions = {n: open_(n) for n in names}
        live, order, closed_prefix = dict(sessions), [], {}
        t0 = sync()
        while live:
            for n in list(live):
                for _ in range(turns[n]):
                    s = live[n]
                    if close_at.get(n) == len(s._done):
                        closed_prefix[n] = s.latents.clone()
                        s.close()
                        del live[n]
                        break
                    block = s.step()
                    if block is None:
                        del live[n]
                        break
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
        return seconds, closed_prefix

    t_inter, _ = interleave("two sessions, different prompts, strict alternation", ["a", "b"])
    interleave("two sessions, k=2 and k=7, 36 and 24 blocks", ["a", "short"])
    interleave("uneven turns (two steps of d for each step of c)", ["d", "c"], turns={"d": 2, "c": 1})
    interleave("three sessions at once", ["a", "c", "e"])
    _, prefix = interleave("one session closed mid-video (a closed before block 10), f runs to the end", ["f", "a"], close_at={"a": 10})

    # the closed session's first 10 blocks are the solo video's first 10 blocks
    s = open_("a")
    for _ in range(10):
        s.step()
    same = bool((s.latents == prefix["a"]).all())
    s.close()
    results["closed session's 10 blocks equal the solo video's first 10"] = same
    log(f"closed session's 10 blocks equal the solo video's first 10: {same}")

    # time: the same two videos one after the other
    t0 = sync()
    for n in ("a", "b"):
        s = open_(n)
        while s.step() is not None:
            pass
        s.close()
    t_seq = sync() - t0
    log(f"time for videos a and b: interleaved {t_inter:.1f} s; one after the other {t_seq:.1f} s ({t_inter / t_seq:.3f}x)")

    # memory per open session
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base, held, opened = torch.cuda.memory_allocated(), [], []
    for n in ("a", "c", "e"):
        opened.append(open_(n))
        held.append((torch.cuda.memory_allocated() - base) / 2**30)
    for s in opened:
        s.close()
    left = (torch.cuda.memory_allocated() - base) / 2**30
    log(f"GPU memory: models {base / 2**30:.2f} GiB; with 1, 2, 3 open sessions +{held[0]:.2f}, +{held[1]:.2f}, +{held[2]:.2f} GiB; after closing all +{left:.2f} GiB; "
        f"peak during this run {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    results["close() frees the sessions' memory"] = left < 0.05
    results["gradients left enabled for the caller"] = grad_after_load and torch.is_grad_enabled()
    log(f"process-wide gradient setting after load and generation: enabled={torch.is_grad_enabled()} (left as the caller had it)")
    return results


def test_interleaved_sessions_match_solo_videos():
    results = run()
    assert all(results.values()), [k for k, v in results.items() if not v]


if __name__ == "__main__":
    out = run(lambda *a: print("INTERLEAVE", *a, flush=True))
    print("INTERLEAVE", "ALL PASS" if all(out.values()) else "FAILED: " + "; ".join(k for k, v in out.items() if not v), flush=True)
