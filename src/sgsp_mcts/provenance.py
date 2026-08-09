"""Source-tree and integration provenance helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re


IGNORED_PARTS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "outputs",
    "build",
    "dist",
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ignored(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    return (
        any(part in IGNORED_PARTS or part.endswith(".egg-info") for part in parts)
        or path.suffix.lower() in {".pyc", ".pyo"}
    )


def verify_source_manifest(root: str | Path) -> str:
    """Verify the manifested source files, then return the manifest SHA-256.

    Extra local integration files outside ``src/`` and ``scripts/`` are
    allowed because real predictor wrappers are deliberately not distributed.
    Their hashes are recorded separately by the run drivers.
    """
    root = Path(root).resolve()
    manifest_path = root / "MANIFEST.sha256"
    entries: dict[str, str] = {}
    for line_number, line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        try:
            expected, relative = line.split("  ", 1)
        except ValueError as exc:
            raise ValueError(f"malformed source manifest line {line_number}") from exc
        relative_path = Path(relative)
        if (
            not SHA256_RE.fullmatch(expected)
            or relative_path.is_absolute()
            or ".." in relative_path.parts
            or relative in entries
        ):
            raise ValueError(f"invalid source manifest entry at line {line_number}")
        entries[relative] = expected

    actual = {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file()
        and path != manifest_path
        and not _ignored(path, root)
    }
    missing = sorted(set(entries) - set(actual))
    protected_extras = sorted(
        relative
        for relative in set(actual) - set(entries)
        if Path(relative).parts[0] in {"src", "scripts"}
    )
    if missing or protected_extras:
        raise ValueError(
            "source manifest file set differs; "
            f"missing={missing}; unmanifested_source={protected_extras}"
        )
    for relative, expected in entries.items():
        if sha256_file(actual[relative]) != expected:
            raise ValueError(f"source manifest checksum mismatch: {relative}")
    return sha256_file(manifest_path)


def require_safe_output_path(path: str | Path, root: str | Path) -> None:
    """Keep generated outputs outside the source tree or under ``outputs/``."""
    root = Path(root).resolve()
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root):
        return
    relative = resolved.relative_to(root)
    if not relative.parts or relative.parts[0] != "outputs":
        raise ValueError(
            "generated outputs inside the repository must be placed under outputs/"
        )
