"""The tarball ``solarian base deploy`` uploads: the project's code, without its data.

Honours the project's ``.gitignore`` and an optional ``.solarianignore`` (same
syntax), on top of what never belongs in a deployment. Only the root files are
read; nested ignore files are not. The digest covers paths and contents only,
so the same code always hashes the same and an unchanged project is not
deployed twice.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import tarfile
from pathlib import Path

import pathspec

#: Never shipped, whatever the ignore files say: recorded data, checkpoints and
#: run outputs live in Base already, and the rest is machine-local.
ALWAYS_IGNORED = (
    ".git/", ".solarian/", "data/", "models/", "outputs/", "wandb/", "__pycache__/", "*.pyc",
    ".venv/", "venv/", "node_modules/", ".DS_Store", "*.egg-info/",
)
IGNORE_FILES = (".gitignore", ".solarianignore")
#: Past this the upload is almost certainly data that slipped through the ignores.
MAX_BUNDLE_BYTES = 500 * 1024 * 1024


def ignore_spec(root: Path) -> pathspec.PathSpec:
    lines = list(ALWAYS_IGNORED)
    for name in IGNORE_FILES:
        path = root / name
        if path.is_file():
            lines.extend(path.read_text().splitlines())
    return pathspec.GitIgnoreSpec.from_lines(lines)


def bundle_files(root: Path) -> list[str]:
    """Paths relative to ``root``, sorted, with ignored directories never walked."""
    spec = ignore_spec(root)
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else f"{rel_dir}/"
        dirnames[:] = sorted(d for d in dirnames if not spec.match_file(f"{rel_dir}{d}/"))
        for name in filenames:
            rel = f"{rel_dir}{name}"
            if not spec.match_file(rel) and not (Path(dirpath) / name).is_symlink():
                out.append(rel)
    return sorted(out)


def bundle_digest(root: Path, files: list[str]) -> str:
    digest = hashlib.sha256()
    for rel in files:
        digest.update(rel.encode() + b"\0")
        digest.update(hashlib.sha256((root / rel).read_bytes()).digest())
    return digest.hexdigest()


def write_bundle(root: Path, files: list[str]) -> bytes:
    """A gzipped tar of ``files``, reproducible: no mtimes, owners or modes beyond executable bits."""
    total = sum((root / rel).stat().st_size for rel in files)
    if total > MAX_BUNDLE_BYTES:
        biggest = sorted(files, key=lambda rel: (root / rel).stat().st_size, reverse=True)[:5]
        raise ValueError(
            f"The bundle would be {total / 1e6:.0f} MB. Largest files: {', '.join(biggest)}. "
            "Add them to .solarianignore."
        )
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=6, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w") as archive:
        for rel in files:
            path = root / rel
            info = tarfile.TarInfo(rel)
            info.size = path.stat().st_size
            info.mode = 0o755 if os.access(path, os.X_OK) else 0o644
            with path.open("rb") as f:
                archive.addfile(info, f)
    return buffer.getvalue()
