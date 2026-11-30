"""The LongLive reference hashes are keyed exactly as the benchmark looks them up. Runs on any machine (no GPU, no torch)."""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stridear import benchmark as B

DEFAULT_KS = [-1, 2, 5, 7, 0]      # as in benchmark.longlive: -1 target-only, 0 drafter-only


def test_longlive_reference_covers_the_default_benchmark():
    looked_up = {(blocks, k, i) for blocks in B.LONGLIVE_BLOCKS for k in DEFAULT_KS for i in B.LONGLIVE_PROMPTS}
    assert set(B.LONGLIVE_REFERENCE) == looked_up and len(looked_up) == 50


def test_longlive_reference_hashes_are_distinct_sha256():
    hashes = list(B.LONGLIVE_REFERENCE.values())
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)
    assert len(set(hashes)) == len(hashes)


def test_other_k_values_have_no_reference():
    assert B.LONGLIVE_REFERENCE.get((24, 3, 1)) is None      # reported without a verdict
    assert B.LONGLIVE_REFERENCE.get((24, 24, 1)) is None     # --k 24 is the target-only schedule but not the key -1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
