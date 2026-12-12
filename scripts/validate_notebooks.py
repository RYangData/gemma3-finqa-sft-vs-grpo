#!/usr/bin/env python3
"""Fail if any notebook in the repo is not valid JSON or not a valid nbformat v4 document."""

import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
notebooks = sorted(p for p in ROOT.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
failed = 0
for path in notebooks:
    try:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        print(f"ok    {path.relative_to(ROOT)} ({len(nb.cells)} cells)")
    except Exception as exc:  # report every broken notebook, not just the first
        failed += 1
        print(f"FAIL  {path.relative_to(ROOT)}: {exc}")
print(f"{len(notebooks) - failed}/{len(notebooks)} notebooks valid")
sys.exit(1 if failed or not notebooks else 0)
