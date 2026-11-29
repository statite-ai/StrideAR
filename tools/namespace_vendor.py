#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Make the vendored upstream code importable as `stridear._vendor.<backbone>.<module>`.

Upstream code imports its own packages by bare top-level names (`from utils.scheduler import ...`,
`from wan.modules.vae import ...`). This script rewrites those imports, in place, to the full
`stridear._vendor.<backbone>.` path and creates the `__init__.py` files that make each folder a regular package.
Nothing else in a file changes: imports are located with `ast` (so strings, comments and code are never touched) and
only the dotted module name inside the import statement is replaced.

Run it after every upstream bump:

    python tools/namespace_vendor.py            # rewrite in place
    python tools/namespace_vendor.py --check    # exit 1 if anything would change (for CI and tests)

It is idempotent: a rewritten import starts with `stridear`, which is never a vendored top-level name.
Relative imports (`from .attention import ...`) already resolve inside the package and are left alone.
"""
import argparse
import ast
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR = os.path.join(REPO, "stridear", "_vendor")
PACKAGE = "stridear._vendor"


def has_python(path):
    return any(f.endswith(".py") for _, _, files in os.walk(path) for f in files)


def backbones():
    return sorted(d for d in os.listdir(VENDOR) if os.path.isdir(os.path.join(VENDOR, d)) and d != "__pycache__")


def top_level_names(root):
    """The names upstream code can import by a bare top-level name: every .py file and every folder holding .py files
    directly under the backbone folder."""
    names = set()
    for entry in os.listdir(root):
        path = os.path.join(root, entry)
        if entry.endswith(".py") and entry != "__init__.py":
            names.add(entry[:-3])
        elif os.path.isdir(path) and entry != "__pycache__" and has_python(path):
            names.add(entry)
    return names


def python_files(root):
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith(".py"):
                yield os.path.join(folder, f)


def edits_for(source, path, names, prefix):
    """[(line index, column, old dotted name, new text)] for every absolute import of a vendored top-level name."""
    lines = source.split("\n")
    edits = []
    for node in ast.walk(ast.parse(source, filename=path)):
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module.split(".")[0] in names:
                line = lines[node.lineno - 1]
                col = line.index("from", node.col_offset) + len("from")
                col += len(line[col:]) - len(line[col:].lstrip())
                edits.append((node.lineno - 1, col, node.module, prefix + node.module))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in names:
                    continue
                if alias.asname is None and "." in alias.name:
                    # `import a.b` binds `a` and needs two statements to keep that meaning; upstream has none today
                    raise SystemExit(f"{path}:{node.lineno}: `import {alias.name}` without `as` is not supported; "
                                     f"extend tools/namespace_vendor.py")
                new = prefix + alias.name + ("" if alias.asname else f" as {alias.name}")
                edits.append((alias.lineno - 1, alias.col_offset, alias.name, new))
    return edits


def rewrite(source, path, names, prefix):
    edits = edits_for(source, path, names, prefix)
    lines = source.split("\n")
    for row, col, old, new in sorted(edits, reverse=True):          # right to left, so columns stay valid
        line = lines[row]
        if line[col:col + len(old)] != old:
            raise SystemExit(f"{path}:{row + 1}: expected `{old}` at column {col}; the import spans lines in a way "
                             f"tools/namespace_vendor.py does not handle")
        lines[row] = line[:col] + new + line[col + len(old):]
    return "\n".join(lines), len(edits)


def missing_inits(root):
    """Every folder from the backbone root down to a folder that holds .py files must be a regular package."""
    out = []
    for folder, dirs, _ in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        if has_python(folder) and not os.path.exists(os.path.join(folder, "__init__.py")):
            out.append(os.path.join(folder, "__init__.py"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="change nothing; exit 1 if a rewrite is needed")
    args = ap.parse_args(argv)
    pending = 0
    inits = [] if os.path.exists(os.path.join(VENDOR, "__init__.py")) else [os.path.join(VENDOR, "__init__.py")]
    for backbone in backbones():
        root = os.path.join(VENDOR, backbone)
        inits += missing_inits(root)
        names = top_level_names(root)
        prefix = f"{PACKAGE}.{backbone}."
        n_imports = n_files = 0
        for path in python_files(root):
            with open(path, encoding="utf-8", newline="") as f:
                source = f.read()
            new, n = rewrite(source, path, names, prefix)
            if n:
                n_imports += n
                n_files += 1
                if not args.check:
                    with open(path, "w", encoding="utf-8", newline="") as f:
                        f.write(new)
        pending += n_imports
        print(f"{backbone}: top-level names {sorted(names)}; "
              f"{n_imports} imports in {n_files} files {'need rewriting' if args.check else 'rewritten'}")
    for path in inits:
        if not args.check:
            open(path, "w").close()
    print(f"__init__.py {'missing' if args.check else 'created'}: {len(inits)}")
    for path in inits:
        print("  " + os.path.relpath(path, REPO))
    if args.check and (pending or inits):
        print("stridear/_vendor is not namespaced; run: python tools/namespace_vendor.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
