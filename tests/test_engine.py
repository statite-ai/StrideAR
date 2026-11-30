# SPDX-License-Identifier: Apache-2.0
"""stridear.engine without a GPU: imports, argument handling, the generate loop and the session contract, on stand-in
backends. The real backbones are checked by the benchmark's latent hashes."""
import ast
import os
import subprocess
import sys

import pytest

import stridear
from stridear import Block, engine

PKG = os.path.dirname(os.path.realpath(stridear.__file__))


def _own_modules():
    return sorted(f for f in os.listdir(PKG) if f.endswith(".py"))


def test_importing_engine_does_not_import_cli():
    code = ("import sys, stridear.engine; "
            "assert 'stridear.cli' not in sys.modules, 'stridear.cli was imported'; "
            "assert 'torch' not in sys.modules, 'torch was imported'; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=os.path.dirname(PKG))
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_nothing_outside_cli_imports_from_cli():
    offenders = []
    for f in _own_modules():
        if f == "cli.py":
            continue
        for node in ast.walk(ast.parse(open(os.path.join(PKG, f)).read())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
                if (node.module or "").split(".")[-1] == "cli" or (node.level and not node.module and "cli" in names[1:]) \
                        or node.module == "stridear" and "cli" in names[1:]:
                    offenders.append((f, node.lineno))
            elif isinstance(node, ast.Import) and any(a.name == "stridear.cli" for a in node.names):
                offenders.append((f, node.lineno))
    assert offenders == []


def test_engine_has_no_backbone_code():
    """engine.py is Apache-2.0 and names the backbone modules only as strings: it imports none of them itself."""
    src = open(os.path.join(PKG, "engine.py")).read()
    assert src.startswith("# SPDX-License-Identifier: Apache-2.0\n")
    imported = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    assert imported == {"__future__", "hashlib", "importlib", "time", "dataclasses", "block", "schedule", "video", "torch"}
    for f in ("__init__.py", "loader.py", "session.py"):
        assert open(os.path.join(PKG, "backbones", "krea", f)).read().startswith("# SPDX-License-Identifier: CC-BY-NC-SA-4.0\n")


def test_old_helpers_are_gone_and_moved_names_resolve():
    from stridear import benchmark, cli, video, weights
    for name in ("run", "run_helios", "run_longlive"):
        assert not hasattr(cli, name)
    assert cli.download is weights.download and cli.write_mp4 is video.write_mp4
    assert callable(weights.fetch_text_encoder) and callable(weights._fetch)
    assert benchmark.latent_sha256 is engine.latent_sha256


def test_block_frames_are_converted_once_on_first_read():
    calls = []
    b = Block(2, False, 0.5, lambda: calls.append(1) or "frames")
    assert calls == [] and b.frames == "frames" and b.frames == "frames" and calls == [1]
    assert Block(0, True, 1.0).frames is None
    assert Block(2, False, 0.5) == b and "frames" not in repr(b)


def test_unknown_backbone():
    with pytest.raises(ValueError, match="unknown backbone"):
        engine.load("wan", "weights")


# ---- stand-in backends -------------------------------------------------------------------------------------------
class _WholeVideo:
    """A backend like LongLive's or Helios's: generate() only."""
    attention, models = "fa3", "the models"

    def generate(self, prompt, anchors, blocks, seed, block_callback=None, **options):
        self.call = dict(prompt=prompt, anchors=anchors, blocks=blocks, seed=seed, block_callback=block_callback, **options)
        return "video"


class _FakeSession(engine.Session):
    def __init__(self, blocks, anchors):
        self.blocks, self.anchors, self.i, self.closed, self._wall_seconds = blocks, anchors, 0, False, None

    def step(self):
        if self.i == self.blocks:
            return None
        self.i += 1
        return Block(self.i - 1, self.i - 1 in self.anchors, 0.25)

    def video(self):
        assert not self.closed
        return ("video", self.i, self._wall_seconds)

    def close(self):
        self.closed = True


class _Stepped:
    """A backend like Krea's: session()."""
    attention, models = "fa3", "the models"

    def session(self, prompt, anchors, blocks, seed, k=None, **options):
        self.call = dict(prompt=prompt, anchors=anchors, blocks=blocks, seed=seed, k=k, **options)
        self.last = _FakeSession(blocks, anchors)
        return self.last

    def encode_prompts(self, prompts):
        return {p: p.upper() for p in prompts}


def test_generate_plans_length_and_schedule():
    b = _WholeVideo()
    e = engine.Engine("longlive", b)
    assert (e.fps, e.attention, e.models, e.blocks_for_seconds(31.9)) == (24, "fa3", "the models", 24)
    assert e.generate("p", k=2, seconds=31.9, kv_mode="window") == "video"
    assert b.call == dict(prompt="p", anchors=[0, 12], blocks=24, seed=42, block_callback=None, kv_mode="window")
    e.generate("p", anchors=(5, 0, 5), blocks=12, seed=7)
    assert (b.call["anchors"], b.call["blocks"], b.call["seed"]) == ([0, 5], 12, 7)
    e.generate("p", anchors=[], blocks=12)                      # every block drafted
    assert b.call["anchors"] == []
    e.generate("p", k=12, blocks=12)                            # every block on the target
    assert b.call["anchors"] == list(range(12))
    assert engine.Engine("krea", _Stepped()).blocks_for_seconds(26.6) == 36


@pytest.mark.parametrize("kw, error", [
    (dict(k=2), TypeError), (dict(k=2, blocks=12, seconds=15.9), TypeError),            # length: exactly one
    (dict(blocks=12), TypeError), (dict(k=2, anchors=[0], blocks=12), TypeError),       # schedule: exactly one
    (dict(k=0, blocks=12), ValueError), (dict(k=13, blocks=12), ValueError),
    (dict(anchors=[12], blocks=12), ValueError), (dict(anchors=[-1], blocks=12), ValueError),
    (dict(k=1, blocks=0), ValueError),
])
def test_generate_rejects_bad_arguments(kw, error):
    for backend in (_WholeVideo(), _Stepped()):
        e = engine.Engine("longlive", backend)
        with pytest.raises(error):
            e.generate("p", **kw)
        assert not hasattr(backend, "call")


def test_generate_on_a_stepped_backend_is_a_loop_over_step():
    b, seen = _Stepped(), []
    e = engine.Engine("krea", b)
    name, n, wall = e.generate("p", k=2, blocks=4, seed=3, steps=5, block_callback=seen.append)
    assert (name, n) == ("video", 4) and wall is not None and wall >= 0
    assert b.call == dict(prompt="p", anchors=[0, 2], blocks=4, seed=3, k=2, steps=5)
    assert [(x.index, x.is_target) for x in seen] == [(0, True), (1, False), (2, True), (3, False)]
    assert b.last.closed


def test_raising_from_block_callback_stops_a_stepped_video_and_closes_its_session():
    b = _Stepped()

    class Stop(Exception):
        pass

    def on_block(block):
        if block.index == 1:
            raise Stop

    with pytest.raises(Stop):
        engine.Engine("krea", b).generate("p", k=2, blocks=4, block_callback=on_block)
    assert b.last.i == 2 and b.last.closed


def test_session_is_krea_only_for_now():
    for backbone in ("longlive", "helios"):
        e = engine.Engine(backbone, _WholeVideo())
        with pytest.raises(NotImplementedError, match="whole-video only for now"):
            e.session("p", k=2, blocks=12)
        with pytest.raises(NotImplementedError, match="Krea only"):
            e.encode_prompts(["p"])
    e = engine.Engine("krea", _Stepped())
    assert e.encode_prompts(["p"]) == {"p": "P"}
    with e.session("p", k=2, blocks=4) as s:
        assert isinstance(s, engine.Session) and not s.closed
        blocks = []
        while (block := s.step()) is not None:
            blocks.append(block.index)
        assert blocks == [0, 1, 2, 3] and s.step() is None
        assert s.video()[2] is None                             # a stepped session has no wall clock of generate()
    assert s.closed


def test_video_latent_hash_is_the_benchmarks():
    torch = pytest.importorskip("torch")
    import hashlib
    t = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4).to(torch.bfloat16)
    v = engine.Video(backbone="krea", prompt="p", seed=42, blocks=1, anchors=[0], attention="fa3", kv_mode=None, fps=16,
                     latents=t, frames=None, seconds=1.0, block_seconds=[1.0])
    assert v.latent_sha256() == hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    assert v.latent_sha256() == engine.latent_sha256(t[:, :2])


def test_backends_take_only_their_own_options():
    import inspect
    pytest.importorskip("torch")
    from stridear import model_krea, model_longlive
    assert list(inspect.signature(model_krea._EngineBackend.__init__).parameters) == [
        "self", "weights", "attention", "text_encoder", "transformer_device", "text_encoder_device", "timestep_shift"]
    assert list(inspect.signature(model_krea._EngineBackend.session).parameters) == [
        "self", "prompt", "anchors", "blocks", "seed", "k", "prompt_embeds", "steps", "start_image", "input_video", "strength"]
    assert list(inspect.signature(model_longlive._EngineBackend.__init__).parameters) == ["self", "weights", "attention"]
    assert list(inspect.signature(model_longlive._EngineBackend.generate).parameters) == [
        "self", "prompt", "anchors", "blocks", "seed", "block_callback", "kv_mode", "decode"]
    assert issubclass(model_krea._EngineSession, engine.Session)
    assert list(inspect.signature(model_longlive._EngineBackend.session).parameters) == [
        "self", "prompt", "anchors", "blocks", "seed", "k", "kv_mode", "decode"]
    assert issubclass(model_longlive.LongLiveSession, engine.Session)
    from stridear import model_helios
    assert not hasattr(model_helios._EngineBackend, "session")


# ---- the backbones layout ----------------------------------------------------------------------------------------
def test_assets_are_where_the_code_reads_them():
    import json
    from stridear import cli
    assert os.path.realpath(cli.EXAMPLES) == os.path.join(PKG, "assets", "examples.json") and len(json.load(open(cli.EXAMPLES))) >= 10
    assert os.path.getsize(os.path.join(PKG, "backbones", "krea", "prompt_embeds_krea.safetensors")) > 1_000_000
    assert not os.path.exists(os.path.join(PKG, "examples.json"))
    assert not os.path.exists(os.path.join(PKG, "prompt_embeds_krea.safetensors"))


def test_engine_loads_backends_from_the_backbones_package():
    assert engine._MODULES == {b: f"stridear.backbones.{b}.session" for b in ("krea", "longlive", "helios")}
    for b in engine.BACKBONES:
        assert sorted(f for f in os.listdir(os.path.join(PKG, "backbones", b)) if f.endswith(".py")) == ["__init__.py", "loader.py", "session.py"]


def test_old_model_modules_re_export_everything_without_warnings():
    import importlib
    import warnings
    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    for b in ("krea", "longlive", "helios"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            old = importlib.reload(importlib.import_module(f"stridear.model_{b}"))
        loader = importlib.import_module(f"stridear.backbones.{b}.loader")
        session = importlib.import_module(f"stridear.backbones.{b}.session")
        for m in (loader, session):
            for name, value in vars(m).items():
                if not name.startswith("__"):
                    assert getattr(old, name) is getattr(session, name, value) or getattr(old, name) is value, (b, name)
    from stridear import model_helios, model_krea, model_longlive
    from stridear.backbones.krea.loader import Models as KreaModels, cached_prompt_embeds
    from stridear.backbones.krea.session import StrideARSession
    from stridear.backbones.longlive.loader import Models as LongLiveModels
    from stridear.backbones.longlive.session import LongLiveStrideAR
    from stridear.backbones.helios.session import HeliosStrideAR
    assert (model_krea.Models, model_krea.StrideARSession, model_krea.SpecARSession) == (KreaModels, StrideARSession, StrideARSession)
    assert model_krea.cached_prompt_embeds is cached_prompt_embeds and model_krea.DEV == "cuda"
    assert (model_longlive.Models, model_longlive.LongLiveStrideAR, model_longlive.LongLiveSpecAR) == (LongLiveModels, LongLiveStrideAR, LongLiveStrideAR)
    assert (model_helios.HeliosStrideAR, model_helios.HeliosSpecAR) == (HeliosStrideAR, HeliosStrideAR)
    assert os.path.isdir(os.path.join(model_longlive._VENDOR, "configs"))


# ---- sessions on shared models ------------------------------------------------------------------------------------
def test_krea_session_close_frees_its_state_and_stops_it():
    torch = pytest.importorskip("torch")
    from collections import deque
    from stridear.backbones.krea.session import StrideARSession
    s = object.__new__(StrideARSession)
    s.closed, s.frame_context_cache, s.all_latents = False, deque([1, 2]), "latents"
    s.target_kv = s.drafter_kv = [{"k": torch.zeros(1)}]
    StrideARSession.close(s)
    StrideARSession.close(s)                                    # twice is fine
    assert s.closed and s.target_kv is None and s.drafter_kv is None and s.noise is None and s.decode_vae_cache is None
    assert len(s.frame_context_cache) == 0 and s.all_latents == "latents"          # the committed latents stay
    with pytest.raises(RuntimeError, match="closed"):
        s.generate_block()


def test_krea_backend_does_not_switch_gradients_off_for_the_process():
    src = open(os.path.join(PKG, "backbones", "krea", "session.py")).read()
    assert "set_grad_enabled" not in src and src.count("with torch.no_grad():") >= 4
