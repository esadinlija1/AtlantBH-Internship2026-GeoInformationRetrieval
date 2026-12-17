"""geoir.db without a database: version names, value conversion and binary COPY encoding of the rows."""
import json

import numpy as np
import pandas as pd
import pytest
import shapely

from geoir.db.ingest import COPY_TYPES, Dataset, SOURCE_COLUMNS, iter_rows, json_value
from geoir.db.schema import COLUMN_NAMES, table_name


def make_dataset(embeddings=True) -> Dataset:
    rows = [{c: None for c in SOURCE_COLUMNS} for _ in range(2)]
    t = pd.DataFrame(rows)
    t["id"] = [10, 20]
    t["primary_name"] = pd.array(["Kafić A", pd.NA], dtype="string")
    t["aliases"] = [np.array(["Kafic A"], dtype=object), None]
    t["merged_ids"] = [np.array([11, 12]), None]
    t["contact"] = ['{"phones": ["+387 33 000"]}', None]
    t["filters"] = ['{"internet_access": "wlan"}', ""]
    t["lat"] = [43.85, float("nan")]
    t["geometry"] = [shapely.Point(18.41, 43.85), None]
    emb = np.eye(2, 4, dtype=np.float32) if embeddings else None
    return Dataset("vtest", t, emb, None)


def test_table_name_rejects_unsafe_versions():
    assert table_name("v3") == "pois_v3"
    for bad in ("V3", "v3-x", "", "v3;drop", "pois active"):
        with pytest.raises(ValueError):
            table_name(bad)


def test_copy_types_match_columns():
    assert len(COPY_TYPES) == len(COLUMN_NAMES)
    types = dict(zip(COLUMN_NAMES, COPY_TYPES))
    assert types["aliases"] == "text[]" and types["merged_ids"] == "int8[]" and types["id"] == "int8"
    assert types["filters"] == "jsonb" and types["geom"] == "bytea" and types["embedding"] == "vector"


def test_iter_rows_converts_values():
    first, second = (dict(zip(COLUMN_NAMES, r)) for r in iter_rows(make_dataset()))
    assert first["id"] == 10 and isinstance(first["id"], int)
    assert first["aliases"] == ["Kafic A"] and first["merged_ids"] == [11, 12]
    assert first["contact"] == {"phones": ["+387 33 000"]} and first["filters"] == {"internet_access": "wlan"}
    assert shapely.get_srid(shapely.from_wkb(first["geom"])) == 4326
    assert first["embedding"].shape == (4,)
    assert second["primary_name"] is None and second["lat"] is None and second["geom"] is None
    assert second["aliases"] == [] and second["merged_ids"] == [] and second["filters"] is None


def test_invalid_json_names_the_row():
    ds = make_dataset()
    ds.table.loc[1, "filters"] = "{not json"
    with pytest.raises(ValueError, match="id 20"):
        list(iter_rows(ds))
    assert json_value(json.dumps({})) is None


def test_rows_encode_for_binary_copy():
    """Every row dumps with the binary dumpers COPY uses (vector registered under a stand-in oid)."""
    from pgvector.psycopg.vector import register_vector_info
    from psycopg import adapt, postgres
    from psycopg.pq import Format
    from psycopg.types import TypeInfo

    class Context:
        adapters = adapt.AdaptersMap(postgres.adapters)
        connection = None

    register_vector_info(Context, TypeInfo("vector", 990001, 990002))
    types = Context.adapters.types
    oids = [types[t[:-2]].array_oid if t.endswith("[]") else types[t].oid for t in COPY_TYPES]
    tx = adapt.Transformer(Context)
    tx.set_dumper_types(oids, Format.BINARY)
    for row in iter_rows(make_dataset()):
        out = tx.dump_sequence(row, [Format.BINARY] * len(row))
        assert len(out) == len(COLUMN_NAMES)
