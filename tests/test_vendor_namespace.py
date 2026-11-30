"""The vendored upstream code is importable as stridear._vendor.<backbone>.<module> and nothing touches sys.path.

The first tests run on any machine. The ones that import vendored modules need that backbone's dependencies (torch and
the rest of its extra) and are skipped without them.
"""
import ast
import importlib
import os
import pkgutil
import subprocess
import sys

import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
VENDORED_ROOTS = {"krea": {"wan", "utils", "demo_utils", "v2v", "settings"},
                  "longlive": {"pipeline", "utils", "model", "wan_5b"},
                  "helios": {"helios"}}


def test_vendor_tree_is_namespaced():
    r = subprocess.run([sys.executable, os.path.join(REPO, "tools", "namespace_vendor.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_models_do_not_touch_sys_path():
    names = ["model_krea.py", "model_helios.py", "model_longlive.py"]
    names += [os.path.join("backbones", b, f) for b in ("krea", "helios", "longlive") for f in ("loader.py", "session.py")]
    for name in names:
        with open(os.path.join(REPO, "stridear", name)) as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "path":
                assert not (isinstance(node.value, ast.Name) and node.value.id == "sys"), f"{name}:{node.lineno}"


def test_krea_and_longlive_utils_coexist():
    krea = importlib.import_module("stridear._vendor.krea.utils")
    longlive = importlib.import_module("stridear._vendor.longlive.utils")
    assert krea is not longlive
    assert krea.__name__ != longlive.__name__ and krea.__path__ != longlive.__path__
    assert "utils" not in sys.modules or sys.modules["utils"] not in (krea, longlive)


def _vendored_modules(backbone):
    import stridear._vendor
    pkg = importlib.import_module(f"stridear._vendor.{backbone}")
    return sorted(m.name for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + ".", onerror=lambda name: None))


@pytest.mark.parametrize("backbone", sorted(VENDORED_ROOTS))
def test_every_vendored_module_imports(backbone):
    """A module may fail only because a third-party package is not installed (the vendored trees keep upstream's
    training and quantization helpers, whose dependencies the extras do not list). It may never fail on a vendored
    name: that would be an import the namespacing missed."""
    pytest.importorskip("torch")
    os.environ.setdefault("MODEL_FOLDER", "/nonexistent")
    failed = {}
    for name in _vendored_modules(backbone):
        if name.endswith(".setup"):          # upstream's setup.py for its CUDA kernel: runs a build when imported
            continue
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as e:
            missing = (e.name or "").split(".")[0]
            assert missing not in VENDORED_ROOTS[backbone] | {"stridear"}, f"{name}: {e}"
            failed[name] = e.name
        except ImportError as e:             # a third-party package is installed in a version without that symbol
            assert "stridear" not in str(e), f"{name}: {e}"
            failed[name] = str(e)
    print(f"{backbone}: {len(_vendored_modules(backbone))} modules, not importable for a missing dependency: {failed}")
    for root in VENDORED_ROOTS[backbone]:
        assert root not in sys.modules, f"vendored code was imported under the bare name `{root}`"


def test_krea_install_attention_patches_vendored_wan(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    os.environ.setdefault("MODEL_FOLDER", "/nonexistent")
    from stridear import attention as A, model_krea
    if model_krea._HOST:
        pytest.skip("a host `wan` package is imported")
    monkeypatch.setattr(A, "select", lambda backend=None: "fa3")
    try:
        name = model_krea._install_attention()
    except ModuleNotFoundError as e:         # another backbone's environment: Krea's dependencies are not installed
        assert (e.name or "").split(".")[0] not in VENDORED_ROOTS["krea"] | {"stridear"}, e
        pytest.skip(f"Krea dependency not installed: {e.name}")
    assert name == "fa3"
    patched = model_krea._install_attention.patched
    assert "stridear._vendor.krea.wan.modules.attention" in patched and len(patched) > 0
    for name in patched:
        assert name.startswith("stridear._vendor.krea.wan")
        assert sys.modules[name].flash_attention is A.flash_attention
    att = sys.modules["stridear._vendor.krea.wan.modules.attention"]
    assert att.FLASH_ATTN_2_AVAILABLE is True and att.FLASH_ATTN_3_AVAILABLE is True


def test_krea_install_attention_refuses_to_no_op(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from stridear import attention as A, model_krea
    if model_krea._HOST:
        pytest.skip("a host `wan` package is imported")
    monkeypatch.setattr(A, "select", lambda backend=None: "fa3")
    from stridear.backbones.krea import loader
    monkeypatch.setattr(loader, "_ROOT", "stridear._vendor.krea.demo_utils.")   # a root with no attention module
    monkeypatch.setattr(loader, "_krea", lambda name: None)
    with pytest.raises(RuntimeError, match="was patched"):
        model_krea._install_attention()


@pytest.mark.parametrize("kernel", ["fa3", "fa4", "fa2"])
def test_longlive_install_attention_sets_vendored_module(monkeypatch, kernel):
    pytest.importorskip("torch")
    import types
    from stridear import attention as A, model_longlive
    if model_longlive._HOST:
        pytest.skip("a host `wan_5b` package is imported")
    name = "stridear._vendor.longlive.wan_5b.modules.attention"
    monkeypatch.delitem(sys.modules, name, raising=False)       # a fresh import reads the environment
    monkeypatch.setattr(A, "select", lambda backend=None: kernel)
    monkeypatch.setitem(sys.modules, "flash_attn_interface", sys.modules.get("flash_attn_interface")
                        or types.ModuleType("flash_attn_interface"))
    for var in ("LLV2_USE_FA3", "LLV2_USE_FA4"):
        monkeypatch.delenv(var, raising=False)
    flag = {"fa4": "FLASH_ATTN_4_AVAILABLE", "fa2": "FLASH_ATTN_2_AVAILABLE"}.get(kernel)
    if flag:        # this environment may not have that kernel installed; the check under test is the selection
        monkeypatch.setattr(importlib.import_module(name), flag, True)
    assert model_longlive._install_attention() == kernel
    att = sys.modules[name]
    assert model_longlive._install_attention.checked == name
    assert (att._USE_FA3, att._USE_FA4) == {"fa3": (True, False), "fa4": (False, True), "fa2": (False, False)}[kernel]
    assert "wan_5b" not in sys.modules


def test_longlive_install_attention_refuses_wrong_kernel(monkeypatch):
    pytest.importorskip("torch")
    from stridear import attention as A, model_longlive
    if model_longlive._HOST:
        pytest.skip("a host `wan_5b` package is imported")
    att = importlib.import_module("stridear._vendor.longlive.wan_5b.modules.attention")
    monkeypatch.setattr(att, "_USE_FA3", True)                  # the module holds FlashAttention 3 ...
    monkeypatch.setattr(att, "_USE_FA4", False)
    monkeypatch.setattr(A, "select", lambda backend=None: "fa2")   # ... and FlashAttention 2 is asked for
    with pytest.raises(RuntimeError, match="did not take"):
        model_longlive._install_attention()


# ---- the interface for hosts (README "Use from Python")
def test_host_names_are_exported():
    import stridear
    from stridear import blocks_for_seconds, frames_for_blocks, uniform_k   # noqa: F401
    from stridear import cli
    assert stridear.__version__ == "0.4.0"
    assert cli.blocks_for_seconds is blocks_for_seconds and cli.frames_for_blocks is frames_for_blocks
    assert (blocks_for_seconds("krea", 26.6), blocks_for_seconds("longlive", 31.9), blocks_for_seconds("helios", 74)) == (36, 24, 36)
    assert (frames_for_blocks("krea", 36), frames_for_blocks("longlive", 24), frames_for_blocks("helios", 36)) == (426, 765, 1185)


def test_krea_models_defaults_are_unchanged():
    import inspect
    pytest.importorskip("torch")
    from stridear import model_krea
    p = inspect.signature(model_krea.Models.__init__).parameters
    assert list(p) == ["self", "weights", "timestep_shift", "attention", "text_encoder", "transformer_device", "text_encoder_device"]
    assert (p["transformer_device"].default, p["text_encoder_device"].default, model_krea.DEV) == ("cuda", "cuda", "cuda")
    assert inspect.signature(model_krea.load_wan_wrapper).parameters["device"].default is None
    assert inspect.signature(model_krea.load_text_encoder).parameters["device"].default is None


def test_krea_second_weights_folder_reaches_vendored_code(monkeypatch):
    """Krea's settings module reads MODEL_FOLDER once and wan_wrapper copies it; a second folder must reach both."""
    pytest.importorskip("torch")
    from stridear import model_krea
    if model_krea._HOST:
        pytest.skip("a host `wan` package is imported")
    monkeypatch.setenv("MODEL_FOLDER", "/first")
    model_krea._set_model_folder("/first")
    try:
        settings = importlib.import_module("stridear._vendor.krea.settings")
        wrapper = importlib.import_module("stridear._vendor.krea.utils.wan_wrapper")
    except ModuleNotFoundError as e:
        assert (e.name or "").split(".")[0] not in VENDORED_ROOTS["krea"] | {"stridear"}, e
        pytest.skip(f"Krea dependency not installed: {e.name}")
    model_krea._set_model_folder("/second")
    assert (os.environ["MODEL_FOLDER"], settings.MODEL_FOLDER, wrapper.MODEL_FOLDER) == ("/second",) * 3


def test_longlive_block_callback_is_optional():
    import inspect
    pytest.importorskip("torch")
    from stridear import model_longlive
    for fn in (model_longlive.LongLiveStrideAR.generate, model_longlive.LongLiveStrideAR.wrap):
        assert inspect.signature(fn).parameters["block_callback"].default is None
    assert list(inspect.signature(model_longlive.LongLiveStrideAR.generate).parameters)[:6] == ["self", "prompt", "anchors", "num_blocks", "seed", "decode"]


def test_block_is_exported_and_frozen():
    import dataclasses
    import stridear
    from stridear import Block
    from stridear.block import Block as B
    assert Block is B and "Block" in stridear.__all__
    assert [f.name for f in dataclasses.fields(Block)][:3] == ["index", "is_target", "seconds"]
    b = Block(3, True, 1.5)
    assert (b.index, b.is_target, b.seconds, b.frames) == (3, True, 1.5, None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.index = 4


def _bare_longlive_engine(monkeypatch):
    """A LongLiveStrideAR with no models: only the seams `wrap` installs and the per-block bookkeeping."""
    import types
    torch = pytest.importorskip("torch")
    from stridear import model_longlive
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    e = object.__new__(model_longlive.LongLiveStrideAR)
    e.pipe = types.SimpleNamespace(generator="target", sampling_steps=4)
    e._orig_sched = e.pipe._initialize_sample_scheduler = lambda noise: None
    e.target, e.dispatcher, e.drafter_ca, e.kv_mode, e.block_callback = "target", "dispatcher", [], "shared", None
    return e


def _run_blocks(e, n):
    for b in range(n):                     # what LongLive's block loop does through the two seams
        assert e.pipe.generator == "dispatcher"
        e.pipe._initialize_sample_scheduler(None)
        e._close_block(b)


def test_longlive_block_callback_receives_a_block(monkeypatch):
    from stridear import Block
    e, seen = _bare_longlive_engine(monkeypatch), []
    with e.wrap({0, 2}, 4, seen.append):
        _run_blocks(e, 4)
    assert all(type(b) is Block for b in seen)
    assert [(b.index, b.is_target) for b in seen] == [(0, True), (1, False), (2, True), (3, False)]
    assert [b.seconds for b in seen] == e.block_seconds and all(s >= 0 for s in e.block_seconds)


def test_longlive_raising_from_block_callback_stops_the_video_and_restores_the_pipeline(monkeypatch):
    e, seen = _bare_longlive_engine(monkeypatch), []

    class Stop(Exception):
        pass

    def on_block(block):
        seen.append(block.index)
        if block.index == 1:
            raise Stop

    with pytest.raises(Stop):              # the host's own exception, not one from the clean-up
        with e.wrap({0, 2}, 4, on_block):
            _run_blocks(e, 4)
    assert seen == [0, 1] and len(e.block_seconds) == 2
    assert e.pipe.generator == "target" and e.pipe._initialize_sample_scheduler is e._orig_sched
    assert e.block_callback is None
    with e.wrap({0, 2}, 4):                # the next video on the same engine is a normal one
        _run_blocks(e, 4)
    assert len(e.block_seconds) == 4 and seen == [0, 1]
