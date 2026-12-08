# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The package imports from the rest of ``textseal`` only its PRF, and runs under any folder name.

Checked on the AST, so these tests need none of the dependencies installed.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _absolute_imports(path: Path) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
    return names


# The only modules of the rest of textseal that the package uses: TextSeal's PRF and its second key.
_TEXTSEAL_MODULES = {"textseal.watermarking.config", "textseal.watermarking.core"}


def test_textseal_imports_are_the_prf():
    """The package takes TextSeal's PRF from textseal (so the two cannot drift) and nothing else from it."""
    bad = {
        f.relative_to(_ROOT).as_posix(): m
        for f in sorted(_ROOT.rglob("*.py"))
        for m in _absolute_imports(f)
        if (m == "textseal" or m.startswith("textseal.")) and m not in _TEXTSEAL_MODULES
    }
    assert not bad, f"imports from the parent package other than its PRF: {bad}"


def test_no_absolute_self_import():
    """Modules import each other relatively, so the folder can be copied out or renamed.

    Tests are exempt: they resolve the package name from their own path at runtime.
    """
    pkg = _ROOT.name
    bad = {
        f.relative_to(_ROOT).as_posix(): m
        for f in sorted(_ROOT.rglob("*.py"))
        if f.parent.name != "tests"
        for m in _absolute_imports(f)
        if m == pkg or m.startswith(pkg + ".")
    }
    assert not bad, f"absolute self-imports: {bad}"


def test_every_third_party_import_is_declared():
    """A direct import missing from requirements.txt fails on a fresh install."""
    req = (_ROOT / "requirements.txt").read_text(encoding="utf-8")
    declared = {
        re.split(r"[<>=;\[ ]", line.strip())[0].lower()
        for line in req.splitlines()
        if line.strip() and not line.startswith("#")
    }
    if "traker" in declared:
        declared.add("trak")  # distribution name -> module name
    local = {p.stem for p in _ROOT.rglob("*.py")} | {d.name for d in _ROOT.rglob("*") if d.is_dir()}
    missing = {}
    for f in sorted(_ROOT.rglob("*.py")):
        for m in _absolute_imports(f):
            top = m.split(".")[0]
            if top in sys.stdlib_module_names or top in local or top.lower() in declared or top == "textseal":
                continue
            missing.setdefault(top, f.relative_to(_ROOT).as_posix())
    assert not missing, f"undeclared third-party imports: {missing}"
