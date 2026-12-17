"""Versioned dataset files in data/processed: names, version discovery, manifest and checksums.

A dataset version `<ver>` (v4, v5, ...) is a set of files written by `geoir.data.prepare`:

    pois_<ver>.parquet              the search table
    pois_<ver>_embeddings.npy       one embedding per table row, same order (optional)
    pois_<ver>_bm25.pkl             pre-tokenized BM25 index over nlp_text (optional)
    pois_<ver>.manifest.json        version, model, row count, filter keys, input checksums

    >>> paths_for("v4", Path("data/processed")).bm25.name
    'pois_v4_bm25.pkl'
    >>> version_number("v12"), version_number("dev")
    (12, None)
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROCESSED_DIR = Path("data/processed")
VERSION_RE = re.compile(r"^v(\d+)$")
_FILE_RE = re.compile(r"^pois_(v\d+)(?:\.parquet|_embeddings\.npy|_bm25\.pkl|\.manifest\.json)$")


@dataclass(frozen=True)
class DatasetPaths:
    version: str
    table: Path
    embeddings: Path
    bm25: Path
    manifest: Path

    def existing(self) -> list[Path]:
        return [p for p in (self.table, self.embeddings, self.bm25, self.manifest) if p.exists()]


def paths_for(version: str, processed_dir: Path = PROCESSED_DIR) -> DatasetPaths:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", version):
        raise ValueError(f"invalid version {version!r}: use letters, digits, '_', '-' or '.' (e.g. v4)")
    d = Path(processed_dir)
    return DatasetPaths(version, d / f"pois_{version}.parquet", d / f"pois_{version}_embeddings.npy",
                        d / f"pois_{version}_bm25.pkl", d / f"pois_{version}.manifest.json")


def version_number(version: str) -> int | None:
    m = VERSION_RE.match(version)
    return int(m.group(1)) if m else None


def existing_versions(processed_dir: Path = PROCESSED_DIR) -> list[str]:
    """Numbered versions (vN) with any file in `processed_dir`, in ascending order."""
    d = Path(processed_dir)
    found = {m.group(1) for p in d.iterdir() if (m := _FILE_RE.match(p.name))} if d.exists() else set()
    return sorted(found, key=version_number)


def next_version(processed_dir: Path = PROCESSED_DIR) -> str:
    """The first unused vN after the highest one present (v1 in an empty folder)."""
    versions = existing_versions(processed_dir)
    return f"v{version_number(versions[-1]) + 1 if versions else 1}"


def latest_version(processed_dir: Path = PROCESSED_DIR) -> str | None:
    """The highest vN that has a manifest, i.e. a complete output of prepare.py."""
    complete = [v for v in existing_versions(processed_dir) if paths_for(v, processed_dir).manifest.exists()]
    return complete[-1] if complete else None


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(version: str, processed_dir: Path = PROCESSED_DIR) -> dict[str, Any] | None:
    path = paths_for(version, processed_dir).manifest
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_manifest(manifest: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
