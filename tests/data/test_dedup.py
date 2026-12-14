"""Unit tests of geoir.data.dedup on small hand-made GeoDataFrames (no data files needed).

Coordinates are around Sarajevo; at this latitude 0.0001 degrees is about 11 m north-south and 8 m east-west.
"""
import json

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box

from geoir.data.dedup import (compatible, deduplicate, norm_phone, norm_val, norm_web, prepare, primary_category,
                              similar_names, step_compatible, step_identical, step_near_duplicates,
                              step_point_in_polygon, step_point_near_polygon, step_shared_contact, step_wikidata)

LON, LAT = 18.41, 43.85


def poi(id, geometry, version=1, timestamp=1, tags=None, **cols):
    """One pyrosm-like row: metadata, a JSON `tags` column and tag columns."""
    return {"id": id, "version": version, "timestamp": timestamp, "changeset": 0, "visible": True,
            "osm_type": "node" if geometry.geom_type == "Point" else "way",
            "tags": json.dumps(tags) if tags else None, "geometry": geometry, **cols}


def frame(*rows) -> gpd.GeoDataFrame:
    df = pd.DataFrame(rows)
    for c in ("name", "amenity", "shop", "phone", "website"):
        if c not in df:
            df[c] = None
    return gpd.GeoDataFrame(df, geometry="geometry", crs=4326)


def pt(dx=0.0, dy=0.0):
    return Point(LON + dx, LAT + dy)


def square(half=0.0005, dx=0.0, dy=0.0):
    return box(LON + dx - half, LAT + dy - half, LON + dx + half, LAT + dy + half)


def ids(gdf):
    return sorted(gdf["id"])


# --------------------------------------------------------------------------- helpers
def test_norm_val_and_compatible():
    assert norm_val(" Јањач ") == norm_val("janjač") == "janjač"
    assert norm_val(3) == 3
    assert compatible({"name": "Јањач", "amenity": "cafe"}, {"name": "Janjač", "phone": "1"})
    assert not compatible({"name": "Janjač"}, {"name": "Janjac"})          # missing diacritic counts as different


@pytest.mark.parametrize("raw, expected", [
    ("+387 33 123-456", "33123456"), ("00387 61 234 567", "61234567"), ("033/123-456", "33123456"), ("123", None),
])
def test_norm_phone(raw, expected):
    assert norm_phone(raw) == expected


def test_phone_field_is_split_on_separators():
    # "/" separates several numbers in one field, so "033/123-456" in a row is two fragments, neither a number
    g = prepare(frame(poi(1, pt(), name="A", amenity="cafe", phone="033 111 222; 061 333 444"),
                      poi(2, pt(0.0001), name="A", amenity="cafe", phone="061 333 444"),
                      poi(3, pt(0.0002), name="A", amenity="cafe", phone="033/123-456")))
    out, report = step_shared_contact(g)
    assert report["value"].tolist() == ["61333444"] and ids(out) == [1, 3]


def test_norm_web():
    assert norm_web("https://www.Example.ba/") == "example.ba"
    assert norm_web("   ") is None


def test_similar_names():
    assert similar_names("toplik", "restoran toplik")
    assert not similar_names("gazprom tuzla 1", "gazprom tuzla 2")
    assert not similar_names("moja apoteka boska", "moja apoteka boska 2")
    assert not similar_names("", "x")


def test_primary_category_skips_yes_and_missing_columns():
    df = pd.DataFrame({"amenity": ["yes", None], "shop": ["bakery", None], "natural": [None, "peak"]})
    assert primary_category(df).tolist() == ["bakery", "peak"]


def test_prepare_sorts_newest_first_and_adds_helpers():
    g = prepare(frame(poi(1, pt(), version=1, name="A"), poi(2, pt(0.01), version=3, name="B")))
    assert g["id"].tolist() == [2, 1]
    assert {"geom_key", "content_key", "merged_ids"} <= set(g.columns)
    assert g["merged_ids"].tolist() == [[], []]


def test_content_key_ignores_metadata_and_tag_order():
    a = poi(1, pt(), version=1, timestamp=5, tags={"a": "1", "b": "2"}, name="X")
    b = poi(2, pt(), version=9, timestamp=7, tags={"b": "2", "a": "1"}, name="X")
    g = prepare(frame(a, b))
    assert g["content_key"].nunique() == 1


# --------------------------------------------------------------------------- 1.1 / 1.2
def test_identical_keeps_highest_version():
    g = prepare(frame(poi(1, pt(), version=1, name="Kafić", amenity="cafe"),
                      poi(2, pt(), version=4, name="Kafić", amenity="cafe"),
                      poi(3, pt(0.01), name="Other", amenity="cafe")))
    out, report = step_identical(g)
    assert ids(out) == [2, 3]
    assert out.set_index("id").at[2, "merged_ids"] == [1]
    assert report.to_dict("records") == [{"kept_id": 2, "dropped_id": 1}]


def test_compatible_merges_and_fills_missing_values():
    g = prepare(frame(poi(1, pt(), version=2, name="Јањач", amenity="cafe"),
                      poi(2, pt(), version=1, name="Janjač", amenity="cafe", phone="033 123 456",
                          tags={"wheelchair": "yes"})))
    out, merged, kept_apart = step_compatible(g)
    row = out.set_index("id").loc[1]
    assert ids(out) == [1] and row["merged_ids"] == [2]
    assert row["phone"] == "033 123 456" and json.loads(row["tags"]) == {"wheelchair": "yes"}
    assert len(merged) == 1 and kept_apart.empty


def test_same_geometry_different_content_stays_apart():
    g = prepare(frame(poi(1, pt(), name="ARIA", shop="mall"), poi(2, pt(), name="Telecom Centar", shop="mall")))
    out, merged, kept_apart = step_compatible(g)
    assert ids(out) == [1, 2] and merged.empty
    assert kept_apart.iloc[0]["differ_in"] == ["name"]


# --------------------------------------------------------------------------- 1.3
def test_point_in_polygon_same_name_and_category_merges_into_point():
    g = prepare(frame(poi(1, pt(), name="Pekara Edin", shop="bakery"),
                      poi(2, square(), name="pekara edin", shop="bakery", tags={"building": "yes"})))
    out, merged, review = step_point_in_polygon(g)
    assert ids(out) == [1]
    row = out.set_index("id").loc[1]
    assert row["merged_ids"] == [2] and json.loads(row["tags"]) == {"building": "yes"}
    assert row.geometry.geom_type == "Point" and review.empty


def test_point_in_polygon_needs_the_same_category():
    g = prepare(frame(poi(1, pt(), name="Bingo", shop="supermarket"), poi(2, square(), name="Bingo", shop="mall")))
    out, merged, review = step_point_in_polygon(g)
    assert ids(out) == [1, 2] and merged.empty
    assert review["reason"].tolist() == ["same name, different category"]


def test_point_in_polygon_with_two_matching_points_is_ambiguous():
    g = prepare(frame(poi(1, pt(0.0001), name="Kafić", amenity="cafe"), poi(2, pt(-0.0001), name="Kafić", amenity="cafe"),
                      poi(3, square(), name="Kafić", amenity="cafe")))
    out, merged, review = step_point_in_polygon(g)
    assert ids(out) == [1, 2, 3] and merged.empty
    assert set(review["reason"]) == {"several points in polygon"}


def test_unnamed_point_in_polygon_is_not_merged():
    g = prepare(frame(poi(1, pt(), amenity="cafe"), poi(2, square(), amenity="cafe")))
    out, merged, _ = step_point_in_polygon(g)
    assert ids(out) == [1, 2] and merged.empty


# --------------------------------------------------------------------------- 1.4
def test_wikidata_merges_close_rows_and_keeps_the_point():
    g = prepare(frame(poi(1, square(), name="Vječna Vatra memorial", tags={"wikidata": "Q1"}, version=5),
                      poi(2, pt(), name="Vječna vatra", tags={"wikidata": "Q1"})))
    out, report = step_wikidata(g)
    assert ids(out) == [2] and out.iloc[0]["merged_ids"] == [1]
    assert report.iloc[0]["decision"] == "merged" and report.iloc[0]["max_dist_m"] == 0


def test_wikidata_far_apart_or_brand_id_is_kept():
    g = prepare(frame(poi(1, pt(), name="A", tags={"wikidata": "Q1"}), poi(2, pt(0.05), name="B", tags={"wikidata": "Q1"}),
                      poi(3, pt(0.1), name="Telemach", tags={"wikidata": "Q9"}),
                      poi(4, pt(0.1001), name="Telemach", tags={"wikidata": "Q9", "brand:wikidata": "Q9"})))
    out, report = step_wikidata(g)
    assert ids(out) == [1, 2, 3, 4]
    assert report["decision"].tolist() == ["kept separate"]                # Q9 is a brand id: not even reported


# --------------------------------------------------------------------------- 1.5
def test_point_just_outside_polygon_is_merged():
    poly = square(half=0.0002)
    near = Point(LON + 0.0002 + 0.0002, LAT)                               # ~16 m east of the polygon edge
    g = prepare(frame(poi(1, near, name="Radon Plaza Hotel", tourism="hotel"),
                      poi(2, poly, name="Radon Plaza Hotel", tourism="hotel")))
    out, report = step_point_near_polygon(g)
    assert ids(out) == [1] and out.iloc[0]["merged_ids"] == [2]
    assert report.iloc[0]["decision"] == "merged" and 10 < report.iloc[0]["dist_m"] < 25


def test_point_far_outside_polygon_is_not_merged():
    g = prepare(frame(poi(1, Point(LON + 0.002, LAT), name="Pijaca", amenity="marketplace"),
                      poi(2, square(half=0.0002), name="Pijaca", amenity="marketplace")))
    out, report = step_point_near_polygon(g)
    assert ids(out) == [1, 2] and report.empty


# --------------------------------------------------------------------------- 1.6
def test_shared_phone_with_contained_name_is_merged():
    g = prepare(frame(poi(1, pt(), name="Toplik", amenity="restaurant", phone="+387 33 123 456", version=3),
                      poi(2, pt(0.0002), name="Restoran Toplik", amenity="restaurant", phone="033 123-456")))
    out, report = step_shared_contact(g)
    assert ids(out) == [1] and out.iloc[0]["merged_ids"] == [2]
    assert report["merged"].tolist() == [True]


@pytest.mark.parametrize("b", [
    {"name": "Gazprom Tuzla 2", "amenity": "fuel"},                          # different numbers in the name
    {"name": "Gazprom Tuzla 1", "amenity": "cafe"},                          # different category
])
def test_shared_phone_without_the_name_or_category_rule_is_kept(b):
    g = prepare(frame(poi(1, pt(), name="Gazprom Tuzla 1", amenity="fuel", phone="033 111 222"),
                      poi(2, pt(0.0002), phone="033 111 222", **b)))
    out, report = step_shared_contact(g)
    assert ids(out) == [1, 2] and report.empty


def test_shared_website_far_apart_is_kept():
    g = prepare(frame(poi(1, pt(), name="Petrol", amenity="fuel", website="https://petrol.ba"),
                      poi(2, pt(0.01), name="Petrol", amenity="fuel", website="www.petrol.ba/")))
    out, report = step_shared_contact(g)
    assert ids(out) == [1, 2] and report.empty


# --------------------------------------------------------------------------- 1.7 + pipeline
def test_near_duplicates_are_reported_not_dropped():
    g = prepare(frame(poi(1, pt(), name="Bijeli vrh", natural="peak"), poi(2, pt(0.00003), name="Bijeli vrh", natural="peak")))
    report = step_near_duplicates(g)
    assert report[["id_left", "id_right"]].values.tolist() == [[1, 2]] and report.iloc[0]["dist_m"] < 10
    assert len(g) == 2


def test_deduplicate_runs_all_steps():
    g = frame(poi(1, pt(), version=2, name="Kafić", amenity="cafe"), poi(2, pt(), version=1, name="Kafić", amenity="cafe"),
              poi(3, pt(0.01), name="Pekara Edin", shop="bakery"), poi(4, square(dx=0.01), name="Pekara Edin", shop="bakery"),
              poi(5, pt(0.05), name="Apoteka", amenity="pharmacy"))
    out, reports = deduplicate(g, verbose=False)
    assert ids(out) == [1, 3, 5]
    assert "geom_key" not in out.columns and "content_key" not in out.columns
    assert dict(zip(out["id"], out["merged_ids"])) == {1: [2], 3: [4], 5: []}
    assert set(reports) == {"1.1_identical", "1.2_compatible", "1.2_kept_apart", "1.3_point_in_polygon", "1.3_review",
                            "1.4_wikidata", "1.5_point_near_polygon", "1.6_shared_contact", "1.7_near_duplicates"}
