"""Smoke test against the real database (docker compose up -d geoir-db): connection, ingest of a tiny synthetic
version, the active version in dataset_versions and a candidate search. Skipped when the database is not reachable.

    pytest tests/db/test_smoke.py -s
"""
import json

import numpy as np
import pytest

pytest.importorskip("psycopg")
geopandas = pytest.importorskip("geopandas")
shapely = pytest.importorskip("shapely")

from sqlalchemy import text  # noqa: E402

from geoir.db import PostgresPoiRepository, activate_version, get_engine  # noqa: E402
from geoir.db.ingest import SOURCE_COLUMNS, ingest_dataset  # noqa: E402

VERSION = "smoke_test"


@pytest.fixture(scope="module")
def engine():
    eng = get_engine(connect_args={"connect_timeout": 3})
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as e:  # noqa: BLE001 - any connection failure means "no database here"
        pytest.skip(f"database not reachable ({type(e).__name__}); run: docker compose up -d geoir-db")
    yield eng
    eng.dispose()


@pytest.fixture
def processed_dir(tmp_path):
    rows = []
    for i, (name, city, cat, flt) in enumerate([("Kafić A", "Sarajevo", "cafe", {"outdoor_seating": "yes"}),
                                                ("Apoteka B", "Sarajevo", "pharmacy", None),
                                                ("Pekara C", "Mostar", "bakery", {"wheelchair": "yes"})]):
        row = {c: None for c in SOURCE_COLUMNS}
        row.update(id=100 + i, osm_type="node", primary_name=name, aliases=[name.lower()], primary_category=cat,
                   category_key="amenity", lat=43.8 + i / 100, lon=18.4, city=city, merged_ids=[900 + i],
                   filters=json.dumps(flt) if flt else None, nlp_text=f"{name.lower()} {cat}",
                   geometry=shapely.Point(18.4, 43.8 + i / 100))
        rows.append(row)
    gdf = geopandas.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    gdf.to_parquet(tmp_path / f"pois_{VERSION}.parquet")
    np.save(tmp_path / f"pois_{VERSION}_embeddings.npy", np.eye(3, 8, dtype=np.float32))
    (tmp_path / f"pois_{VERSION}.manifest.json").write_text(json.dumps({"version": VERSION, "model": "test"}))
    return tmp_path


def test_connection_ingest_and_active_version(engine, processed_dir):
    repo = PostgresPoiRepository(engine)
    with engine.connect() as conn:
        print("\n" + conn.execute(text("SELECT version()")).scalar())
    previous = None
    try:
        previous = repo.get_active_version()
    except Exception:  # noqa: BLE001 - dataset_versions does not exist yet
        pass

    try:
        summary = ingest_dataset(VERSION, processed_dir, str(engine.url.render_as_string(hide_password=False)),
                                 activate=True, replace=True, verbose=False)
        assert summary["row_count"] == 3 and summary["embedding_dim"] == 8

        active = repo.get_active_version()
        print(f"active version: {active}")
        print("dataset_versions:", [(v["version"], v["is_active"], v["row_count"]) for v in repo.list_versions()])
        assert active == VERSION

        hits = repo.search_candidates("sarajevo", np.eye(1, 8, dtype=np.float32)[0], limit=10)
        assert list(hits["id"]) == [100, 101]
        assert hits["similarity"].iloc[0] == pytest.approx(1.0)
        assert hits["filters"].iloc[0] == {"outdoor_seating": "yes"}
        assert repo.search_candidates(None, None, limit=10)["id"].tolist() == [100, 101, 102]
    finally:
        # leave the database as it was: the previous version active again, the smoke table gone
        with engine.begin() as conn:
            if previous and previous != VERSION:
                activate_version(conn, previous)
            else:
                conn.execute(text("DROP VIEW IF EXISTS public.pois_active"))
            conn.execute(text(f"DROP TABLE IF EXISTS public.pois_{VERSION}"))
            conn.execute(text("DELETE FROM public.dataset_versions WHERE version = :v"), {"v": VERSION})
