#!/usr/bin/env python3
"""Write a deterministic SHA-256 manifest for the focused package."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "MANIFEST.sha256"
IGNORED_PARTS = {
    ".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache",
    "outputs", "build", "dist",
}


def ignored(path: Path) -> bool:
    parts = path.relative_to(ROOT).parts
    return (
        any(part in IGNORED_PARTS or part.endswith(".egg-info") for part in parts)
        or path.suffix.lower() in {".pyc", ".pyo"}
    )


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


files = sorted(
    path for path in ROOT.rglob("*")
    if path.is_file() and path != OUTPUT and not ignored(path)
)
OUTPUT.write_text(
    "".join(f"{digest(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in files),
    encoding="utf-8",
)
print(f"wrote {OUTPUT.name} for {len(files)} files")
