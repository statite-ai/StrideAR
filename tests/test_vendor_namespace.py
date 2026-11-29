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
    for name in ("model_krea.py", "model_helios.py", "model_longlive.py"):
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
    monkeypatch.setattr(model_krea, "_ROOT", "stridear._vendor.krea.demo_utils.")   # a root with no attention module
    monkeypatch.setattr(model_krea, "_krea", lambda name: None)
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
    att = importlib.import_module(name) if kernel == "fa4" else None
    if kernel == "fa4":
        monkeypatch.setattr(att, "FLASH_ATTN_4_AVAILABLE", True)   # FlashAttention 4 only installs on Blackwell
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
