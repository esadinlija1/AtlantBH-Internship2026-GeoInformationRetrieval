"""Unit tests of geoir.data.artifacts (version names, discovery, checksums)."""
import hashlib

import pytest

from geoir.data.artifacts import (existing_versions, latest_version, next_version, paths_for, sha256_file,
                                  version_number)


def touch(d, *names):
    for n in names:
        (d / n).write_bytes(b"x")


def test_paths_for():
    p = paths_for("v4")
    assert [x.name for x in (p.table, p.embeddings, p.bm25, p.manifest)] == [
        "pois_v4.parquet", "pois_v4_embeddings.npy", "pois_v4_bm25.pkl", "pois_v4.manifest.json"]
    with pytest.raises(ValueError):
        paths_for("../v4")


def test_versions_are_discovered_and_incremented(tmp_path):
    assert existing_versions(tmp_path) == [] and next_version(tmp_path) == "v1" and latest_version(tmp_path) is None
    touch(tmp_path, "pois_v2.parquet", "pois_v3_embeddings.npy", "pois_v10_bm25.pkl", "pois_clean.parquet",
          "pois_v2_filters.txt", "pois_v9.manifest.json")
    assert existing_versions(tmp_path) == ["v2", "v3", "v9", "v10"]
    assert next_version(tmp_path) == "v11"
    assert latest_version(tmp_path) == "v9"           # only versions with a manifest are complete
    assert next_version(tmp_path / "missing") == "v1"


def test_version_number_and_sha256(tmp_path):
    assert version_number("v7") == 7 and version_number("v7a") is None
    (tmp_path / "f").write_bytes(b"geoir")
    assert sha256_file(tmp_path / "f") == hashlib.sha256(b"geoir").hexdigest()
