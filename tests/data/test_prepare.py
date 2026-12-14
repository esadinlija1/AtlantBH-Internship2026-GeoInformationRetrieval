"""Unit tests of geoir.data.prepare on hand-made POIs and boundaries (no data files or model needed)."""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from geoir.data.prepare import (OUTPUT_COLUMNS, admin_units, bih_boundaries, build_table, category_of, contact_of,
                                embed, filters_of, is_filter_value, is_foreign, latin_admin_name,
                                names_of, nlp_text_of, representative_points, resolve_city, to_latin)
from geoir.query.normalize import normalize_query


# --------------------------------------------------------------------------- location helpers
@pytest.mark.parametrize("raw, latin", [
    ("Општина Пале (РС) / Opština Pale (RS)", "Opština Pale (RS)"),
    ("Лопаре", "Lopare"),
    ("Бања Лука", "Banja Luka"),
    ("Srednjobosanski kanton / Županija Središnja Bosna", "Srednjobosanski kanton, Županija Središnja Bosna"),
    ("Mostar", "Mostar"),
    (None, None),
])
def test_latin_admin_name(raw, latin):
    assert latin_admin_name(raw) == latin


def test_to_latin_keeps_case_of_digraphs():
    assert to_latin("Љубушки ЏАМИЈА") == "Ljubuški DžAMIJA"


def test_is_foreign():
    assert is_foreign(json.dumps({"ref:RS:opstina": "70173"}))
    assert is_foreign({"ISO3166-2": "HR-19"})
    assert not is_foreign({"ISO3166-2": "BA-BIH"}) and not is_foreign(None)


def test_representative_points_keep_points_and_move_polygons_inside():
    geo = gpd.GeoSeries([Point(1, 1), box(0, 0, 2, 2)], crs=4326)
    rep = representative_points(geo)
    assert rep.iloc[0] == Point(1, 1) and rep.iloc[1].within(box(0, 0, 2, 2))


def boundaries():
    """BiH outline, one entity, one canton, a city unit (level 6) inside a municipality (level 7), a second
    municipality with a Cyrillic name, and a Serbian unit that lies inside the outline."""
    rows = [
        ("Bosna i Hercegovina", "2", box(18, 43, 19, 44), {}),
        ("Federacija Bosne i Hercegovine", "4", box(18, 43, 19, 44), {}),
        ("Kanton Sarajevo", "5", box(18, 43.5, 19, 44), {}),
        ("Grad Sarajevo", "6", box(18.3, 43.8, 18.5, 43.9), {}),
        ("Općina Centar", "7", box(18.3, 43.8, 18.6, 43.95), {}),
        ("Општина Пале / Opština Pale", "7", box(18.6, 43.8, 18.8, 43.9), {}),
        ("Općina Ilijaš", "7", box(18.2, 43.9, 18.3, 44.0), {}),
        ("Opština Ljubovija", "7", box(18.9, 43.1, 19.0, 43.2), {"ref:RS:opstina": "1"}),
        (None, "7", box(18.0, 43.0, 18.1, 43.1), {}),
    ]
    return gpd.GeoDataFrame({"name": [r[0] for r in rows], "admin_level": [r[1] for r in rows],
                             "tags": [json.dumps(r[3]) for r in rows]}, geometry=[r[2] for r in rows], crs=4326)


def test_bih_boundaries_drop_foreign_and_unnamed_units():
    names = set(bih_boundaries(boundaries())["name"])
    assert "Opština Ljubovija" not in names and None not in names and "Grad Sarajevo" in names


def test_admin_units_by_level_in_latin():
    pts = gpd.GeoSeries([Point(18.4, 43.85), Point(18.7, 43.85), Point(18.25, 43.95), Point(17.5, 42.0)], crs=4326)
    admin = admin_units(pts, bih_boundaries(boundaries()))
    assert admin.loc[0].tolist() == ["Federacija Bosne i Hercegovine", "Kanton Sarajevo", "Grad Sarajevo", "Općina Centar"]
    assert admin.loc[1, "municipality"] == "Opština Pale" and pd.isna(admin.loc[1, "city_unit"])
    assert admin.loc[3].isna().all()                                       # outside BiH


def test_resolve_city_prefers_osm_then_level_6_then_level_7():
    admin = pd.DataFrame({"city_unit": ["Grad Sarajevo", None, None, None],
                          "municipality": ["Općina Centar", "Opština Pale", None, "Općina Ilijaš"]})
    osm = pd.Series([None, None, None, "Бања Лука"], dtype=object)
    city, source = resolve_city(osm, admin)
    assert city.tolist() == ["Grad Sarajevo", "Opština Pale", None, "Banja Luka"]
    assert source.tolist() == ["spatial", "spatial", None, "osm"]


# --------------------------------------------------------------------------- fields
def test_names_of_collects_aliases_without_the_name():
    a = {"name": "Orac", "name:sr": "Орач", "alt_name": "Orač;ORAC", "name:en": "orac"}
    assert names_of(a) == ("Orac", ["Орач", "Orač"])
    assert names_of({"alt_name": "X"}) == (None, ["X"])


def test_category_of_prefers_specific_value():
    assert category_of({"amenity": "yes", "shop": "bakery;cafe"}) == ("shop", "bakery")
    assert category_of({"tourism": "yes"}) == ("tourism", "yes")
    assert category_of({"name": "X"}) == (None, None)


def test_filters_skip_category_building_and_name_keys():
    a = {"outdoor_seating": "yes", "amenity": "yes", "building": "yes", "building:levels": "no", "name": "yes",
         "cuisine": "yes", "name:signed": "no", "alt_name": "no", "smoking": "Yes", "religion": "muslim",
         "operator:type": "private", "ownership": "private", "source": "yes"}
    assert filters_of(a) == {"outdoor_seating": "yes", "smoking": "yes"}


@pytest.mark.parametrize("value, ok", [
    ("yes", True), ("no", True), ("wlan", True), ("only", True), ("limited", True), ("outside", True),
    ("customers", True), ("yes;only", True), ("outdoor", False), ("Mo-Fr 10:00-22:00", False), ("5 km", False),
    ("konzum", False),
])
def test_is_filter_value(value, ok):
    assert is_filter_value(value) is ok


def test_filters_of_keeps_multi_valued_filters():
    a = {"internet_access": "wlan", "smoking": " Outside ", "wheelchair": "limited", "takeaway": "only",
         "delivery": "Mo-Fr 10:00-22:00", "swimming_pool": "outdoor", "amenity": "cafe", "name": "X"}
    assert filters_of(a) == {"internet_access": "wlan", "smoking": "outside", "wheelchair": "limited",
                             "takeaway": "only"}


def test_contact_of():
    a = {"phone": "033 1; 033 2", "contact:phone": "033 1", "contact:website": "https://x.ba", "email": "a@x.ba"}
    assert contact_of(a) == {"phones": ["033 1", "033 2"], "website": "https://x.ba", "email": "a@x.ba"}
    assert contact_of({}) == {}


# --------------------------------------------------------------------------- nlp_text
def test_nlp_text_is_normalized_without_location_or_duplicates():
    a = {"name": "Kafe bar „Jaz“", "amenity": "cafe", "cuisine": "coffee_shop;Balkan", "brand": "Jaz",
         "addr:street": "Obala", "addr:city": "Trebinje", "outdoor_seating": "yes"}
    flt = {"outdoor_seating": "yes", "smoking": "no", "internet_access": "wlan", "access": "yes"}
    text = nlp_text_of(a, "Kafe bar „Jaz“", ["Кафе бар Јаз"], flt)
    # the Cyrillic alias is the name again after normalization and goes; the brand is a separate part and stays
    assert text == "kafe bar jaz cafe coffee shop balkan jaz outdoor seating"
    assert text == normalize_query(text).clean                             # already in query normal form
    assert "trebinje" not in text and "obala" not in text


def test_nlp_text_of_unnamed_poi():
    assert nlp_text_of({"natural": "peak"}, None, [], {}) == "peak"
    assert nlp_text_of({"tourism": "yes"}, None, [], {}) == "tourism"


# --------------------------------------------------------------------------- whole table
def dedup_output():
    rows = [
        {"id": 1, "osm_type": "node", "geometry": Point(18.4, 43.85), "name": "Кафић Јаз", "amenity": "cafe",
         "tags": json.dumps({"internet_access": "wlan", "outdoor_seating": "yes", "addr:city": "Сарајево"}),
         "merged_ids": [7]},
        {"id": 2, "osm_type": "way", "geometry": box(18.69, 43.84, 18.71, 43.86), "name": "Apoteka Pale",
         "amenity": "pharmacy", "tags": json.dumps({"wheelchair": "limited", "addr:street": "Srpskih ratnika"}),
         "merged_ids": []},
        {"id": 3, "osm_type": "node", "geometry": Point(18.25, 43.95), "name": None, "amenity": None,
         "tags": json.dumps({"natural": "spring", "drinking_water": "no"}), "merged_ids": []},
    ]
    df = pd.DataFrame(rows).assign(version=1, timestamp=1, changeset=0, visible=True)
    return gpd.GeoDataFrame(df, geometry="geometry", crs=4326)


@pytest.fixture(scope="module")
def table():
    return build_table(dedup_output(), boundaries(), verbose=False).set_index("id")


def test_build_table_columns_and_location(table):
    assert list(table.reset_index().columns) == OUTPUT_COLUMNS
    assert table.loc[1, ["city", "city_source", "canton", "entity"]].tolist() == \
        ["Sarajevo", "osm", "Kanton Sarajevo", "Federacija Bosne i Hercegovine"]
    assert table.loc[2, ["city", "city_source"]].tolist() == ["Opština Pale", "spatial"]
    assert table.loc[3, ["city", "city_source"]].tolist() == ["Općina Ilijaš", "spatial"]
    assert table.loc[2].geometry.geom_type == "Polygon"
    assert box(18.69, 43.84, 18.71, 43.86).contains(Point(table.loc[2, "lon"], table.loc[2, "lat"]))


def test_build_table_filters_and_text(table):
    assert json.loads(table.loc[1, "filters"]) == {"internet_access": "wlan", "outdoor_seating": "yes"}
    assert json.loads(table.loc[2, "filters"]) == {"wheelchair": "limited"}
    assert json.loads(table.loc[3, "filters"]) == {"drinking_water": "no"}
    assert table.loc[1, "nlp_text"] == "kafić jaz cafe outdoor seating"
    assert table.loc[2, "nlp_text"] == "apoteka pale pharmacy"           # no street, no city
    assert table.loc[3, "nlp_text"] == "spring"
    assert list(table.loc[1, "merged_ids"]) == [7]
    assert table.loc[2, "street"] == "Srpskih ratnika"


# --------------------------------------------------------------------------- embeddings
class FakeModel:
    def __init__(self):
        self.seen = None

    def encode(self, texts, **kwargs):
        self.seen, self.kwargs = texts, kwargs
        return np.ones((len(texts), 4), dtype=np.float64)


def test_embed_uses_passage_prefix_and_returns_float32():
    model = FakeModel()
    emb = embed(pd.Series(["kafić", "apoteka"]), model=model)
    assert model.seen == ["passage: kafić", "passage: apoteka"]
    assert model.kwargs["normalize_embeddings"] is True
    assert emb.shape == (2, 4) and emb.dtype == np.float32
