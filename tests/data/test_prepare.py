"""Unit tests of geoir.data.prepare on hand-made POIs and boundaries (no data files or model needed)."""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from geoir.data.prepare import (OUTPUT_COLUMNS, admin_units, clean_neighbourhood_name, neighbourhood_units, bih_boundaries, build_table, category_of, clean_city_name,
                                contact_of,
                                embed, filters_of, is_filter_value, is_foreign, latin_admin_name,
                                names_of, nlp_text_of, representative_points, resolve_city, to_latin)
from geoir.query.normalize import normalize_query, tokenize_for_bm25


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
    assert city.tolist() == ["Sarajevo", "Pale", None, "Banja Luka"]          # cleaned like the gazetteer
    assert source.tolist() == ["spatial", "spatial", None, "osm"]



def test_resolve_city_uses_brcko_distrikt_entity_only():
    admin = pd.DataFrame({"city_unit": [None, None, None], "municipality": [None, None, None],
                          "entity": ["Brčko distrikt Bosne i Hercegovine", "Republika Srpska",
                                     "Federacija Bosne i Hercegovine"]})
    city, source = resolve_city(pd.Series([None, None, None], dtype=object), admin)
    assert city.tolist() == ["Brčko", None, None]
    assert source.tolist() == ["spatial", None, None]

@pytest.mark.parametrize("raw, city", [
    ("Grad Mostar", "Mostar"), ("Općina Jajce", "Jajce"), ("Opština Pale (RS)", "Pale"), ("Općina Trnovo (FBiH)", "Trnovo"),
    ("Grad Široki Brijeg", "Široki Brijeg"), ("Općina Hadžići", "Hadžići"), ("grad Tuzla", "Tuzla"),
    ("Općina Centar Sarajevo", "Sarajevo"), ("Općina Novo Sarajevo", "Sarajevo"), ("Općina Stari Grad Sarajevo", "Sarajevo"),
    ("Općina Novi Grad Sarajevo", "Sarajevo"), ("Grad Sarajevo", "Sarajevo"), ("Sarajevo, Trnovo", "Sarajevo"),
    ("Grad Istočno Sarajevo", "Istočno Sarajevo"), ("Opština Istočno Novo Sarajevo", "Istočno Sarajevo"),
    ("Općina Ilidža", "Ilidža"),                                     # Kanton Sarajevo, but not Grad Sarajevo
    ("Novi Grad", "Novi Grad"), ("Stari Grad", "Stari Grad"), ("Gradačac", "Gradačac"),
    ("Bosanska Gradiška", "Bosanska Gradiška"), ("Grad", "Grad"),
    ("Општина Пале (РС) / Opština Pale (RS)", "Pale"), ("Град Бања Лука", "Banja Luka"),
    ("71000", None), (None, None),
])
def test_clean_city_name(raw, city):
    assert clean_city_name(raw) == city


def test_resolve_city_unifies_spellings_of_one_place():
    admin = pd.DataFrame({"city_unit": [None] * 6, "municipality": ["Općina Ilidža"] * 6})
    osm = pd.Series(["Ilidza", "ILIDŽA", None, "Banjaluka", "Banja Luka", "Banja Luka"], dtype=object)
    city, _ = resolve_city(osm, admin)
    # diacritics and title case win; otherwise the most frequent spelling
    assert city.tolist() == ["Ilidža", "Ilidža", "Ilidža", "Banja Luka", "Banja Luka", "Banja Luka"]


def test_every_city_is_a_gazetteer_name():
    """The city filter compares table cities with gazetteer names: every city (except the deliberately ambiguous
    ones) must be exactly a canonical name of the gazetteer built from the table."""
    from geoir.query.gazetteer import AMBIGUOUS_NAMES, CityGazetteer, _fold
    osm = pd.Series(["Ilidza", "Сарајево", "Grad Mostar", None, "Opština Pale (RS)", "Most"], dtype=object)
    admin = pd.DataFrame({"city_unit": ["Grad Sarajevo"] * 6, "municipality": [None] * 6})
    city, _ = resolve_city(osm, admin)
    frame = pd.DataFrame({"city": city, "lat": 43.8, "lon": 18.4})
    names = {e.canonical_name for e in CityGazetteer.from_frame(frame).entries}
    assert {c for c in city if _fold(c) not in AMBIGUOUS_NAMES} == names == {"Ilidza", "Sarajevo", "Mostar", "Pale"}


# --------------------------------------------------------------------------- fields
def test_names_of_collects_aliases_without_the_name():
    a = {"name": "Orac", "name:sr": "Орач", "alt_name": "Orač;ORAC", "name:en": "orac"}
    assert names_of(a) == ("Orac", ["Orač"])                              # the Cyrillic alias is dropped
    assert names_of({"alt_name": "X"}) == (None, ["X"])


def test_category_of_prefers_specific_value():
    assert category_of({"amenity": "yes", "shop": "bakery;cafe"}) == ("shop", "bakery")
    assert category_of({"tourism": "yes"}) == ("tourism", "yes")
    assert category_of({"name": "X"}) == (None, None)


def test_filters_skip_category_building_and_name_keys():
    a = {"outdoor_seating": "yes", "amenity": "yes", "building": "yes", "building:levels": "no", "name": "yes",
         "cuisine": "yes", "name:signed": "no", "alt_name": "no", "smoking": "Yes", "religion": "muslim",
         "operator:type": "private", "ownership": "private", "source": "yes"}
    assert filters_of(a) == {"outdoor_seating": "yes", "smoking": "yes", "religion": ["muslim"]}


def test_filters_of_enum_tags_are_lowercase_lists():
    a = {"cuisine": "Pizza; italian;pizza", "religion": "muslim", "sport": "yes", "museum": " ",
         "memorial": "plaque", "brand": "Konzum", "amenity": "restaurant"}
    assert filters_of(a) == {"cuisine": ["pizza", "italian"], "religion": ["muslim"], "memorial": ["plaque"]}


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
    # the Cyrillic alias is the name again after normalization and goes; the brand is a separate part and stays;
    # Bosnian labels of amenity=cafe and the cuisines follow the category, except "kafe bar" (already in the name)
    assert text == ("kafe bar jaz cafe kafić kafana kafeterija kafa kahva balkanska kuhinja roštilj coffee shop "
                    "balkan jaz outdoor seating")
    assert text == normalize_query(text).clean                             # already in query normal form
    assert "trebinje" not in text and "obala" not in text


def test_nlp_text_of_unnamed_poi():
    assert nlp_text_of({"natural": "peak"}, None, [], {}) == "peak vrh planina brdo"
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
    assert table.loc[2, ["city", "city_source"]].tolist() == ["Pale", "spatial"]
    assert table.loc[3, ["city", "city_source"]].tolist() == ["Ilijaš", "spatial"]
    assert table.loc[2].geometry.geom_type == "Polygon"
    assert box(18.69, 43.84, 18.71, 43.86).contains(Point(table.loc[2, "lon"], table.loc[2, "lat"]))


def test_build_table_filters_and_text(table):
    assert json.loads(table.loc[1, "filters"]) == {"internet_access": "wlan", "outdoor_seating": "yes"}
    assert json.loads(table.loc[2, "filters"]) == {"wheelchair": "limited"}
    assert json.loads(table.loc[3, "filters"]) == {"drinking_water": "no"}
    assert table.loc[1, "nlp_text"] == "kafić jaz cafe kafana kafe bar kafeterija outdoor seating"
    assert table.loc[2, "nlp_text"] == "apoteka pale pharmacy ljekarna"  # no street, no city
    assert table.loc[3, "nlp_text"] == "spring izvor vrelo česma"
    assert list(table.loc[1, "merged_ids"]) == [7]
    assert table.loc[2, "street"] == "Srpskih ratnika"


# --------------------------------------------------------------------------- embeddings
class FakeModel:
    def __init__(self):
        self.seen = None

    def encode(self, texts, **kwargs):
        self.seen, self.kwargs = texts, kwargs
        return np.ones((len(texts), 4), dtype=np.float64)


def test_embed_has_no_prefix_and_returns_float32():
    model = FakeModel()
    emb = embed(pd.Series(["kafić", "apoteka"]), model=model)
    assert model.seen == ["kafić", "apoteka"]
    assert model.kwargs["normalize_embeddings"] is True
    assert emb.shape == (2, 4) and emb.dtype == np.float32


# --------------------------------------------------------------------------- versioned outputs (main)
@pytest.fixture
def inputs(tmp_path):
    dedup, bounds = tmp_path / "pois_dedup.parquet", tmp_path / "boundaries.parquet"
    dedup_output().to_parquet(dedup)
    boundaries().to_parquet(bounds)
    return dedup, bounds


def run_prepare(inputs, out_dir, *extra):
    from geoir.data import prepare
    prepare.main(["--input", str(inputs[0]), "--boundaries", str(inputs[1]), "--processed-dir", str(out_dir),
                  *extra])


def test_main_writes_versioned_files_and_manifest(inputs, tmp_path, monkeypatch):
    from geoir.data import prepare
    from geoir.data.artifacts import paths_for, sha256_file
    from geoir.retrieval.encoder import BM25Index

    monkeypatch.setattr(prepare, "embed", lambda texts: np.ones((len(texts), 4), dtype=np.float32))
    out = tmp_path / "processed"
    out.mkdir()
    (out / "pois_v3_embeddings.npy").write_bytes(b"old")          # v3 exists, so the next version is v4
    run_prepare(inputs, out)

    paths = paths_for("v4", out)
    assert all(p.exists() for p in (paths.table, paths.embeddings, paths.bm25, paths.manifest))
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert manifest["version"] == "v4" and manifest["use_prefix"] is False and manifest["row_count"] == 3
    assert manifest["model_name"] == "intfloat/multilingual-e5-base" and manifest["embedding_dim"] == 4
    assert manifest["filter_keys"] == ["drinking_water", "internet_access", "outdoor_seating", "wheelchair"]
    assert manifest["inputs"][inputs[0].as_posix()]["sha256"] == sha256_file(inputs[0])
    assert manifest["outputs"]["bm25"]["sha256"] == sha256_file(paths.bm25)

    table = gpd.read_parquet(paths.table)
    bm25 = BM25Index.load(paths.bm25)
    assert bm25.ids == table["id"].tolist()
    assert bm25.corpus_tokens == [tokenize_for_bm25(t) for t in table["nlp_text"]]
    assert manifest["category_labels"]["file"] == "category_labels_bs.json"


def test_main_skips_outputs_and_refuses_to_overwrite(inputs, tmp_path):
    out = tmp_path / "processed"
    run_prepare(inputs, out, "--version", "v7", "--no-embeddings", "--no-bm25")
    manifest = json.loads((out / "pois_v7.manifest.json").read_text(encoding="utf-8"))
    assert manifest["embedding_dim"] is None and manifest["bm25"] is None and manifest["outputs"]["embeddings"] is None
    assert not (out / "pois_v7_embeddings.npy").exists() and not (out / "pois_v7_bm25.pkl").exists()

    with pytest.raises(SystemExit, match="already has files"):
        run_prepare(inputs, out, "--version", "v7", "--no-embeddings")
    run_prepare(inputs, out, "--version", "v7", "--no-embeddings", "--overwrite")
    assert (out / "pois_v7_bm25.pkl").exists()


def test_retriever_loads_a_version(inputs, tmp_path):
    from geoir.retrieval.retrieval import GeoRetriever
    out = tmp_path / "processed"
    run_prepare(inputs, out, "--no-embeddings")
    r = GeoRetriever.from_version(processed_dir=out)
    assert r.version == "v1" and r.embeddings is None and r.encoder.use_prefix is False
    assert r._bm25 is not None                                       # the saved index, not rebuilt
    assert r.search("apoteka", mode="bm25").ids[0] == 2


def test_only_latin_script_aliases_are_kept():
    from geoir.data.prepare import is_latin_script
    assert is_latin_script("Stari most") and is_latin_script("Alte Brücke 2") and is_latin_script("Ølstue")
    assert not is_latin_script("Стари мост") and not is_latin_script("莫斯塔尔古桥") and not is_latin_script("starый")
    a = {"name": "Stari most", "name:en": "Old Bridge", "name:ru": "Старый мост", "name:zh": "莫斯塔尔古桥",
         "name:ar": "جسر موستار القديم", "alt_name": "Most;Мост"}
    assert names_of(a) == ("Stari most", ["Old Bridge", "Most"])


def test_place_of_worship_labels_need_all_conditions():
    mosque = nlp_text_of({"amenity": "place_of_worship", "religion": "muslim"}, None, [], {})
    church = nlp_text_of({"amenity": "place_of_worship", "religion": "christian", "denomination": "roman_catholic"},
                         None, [], {})
    assert "džamija" in mosque and "crkva" not in mosque
    assert "katolička crkva" in church and "džamija" not in church
    assert "džamija" not in nlp_text_of({"amenity": "school", "religion": "muslim"}, None, [], {})


@pytest.mark.parametrize("raw, name", [('MZ "Bistrik"', "Bistrik"), ("Mjesna zajednica Šuica", "Šuica"),
                                       ("Месна заједница Саставци", "Sastavci"), ("Гомјеница / Gomjenica", "Gomjenica"),
                                       ("Grbavica II", "Grbavica"), ("Dobrinja IV", "Dobrinja"), ("Istok I", "Istok"),
                                       ("Ivan", "Ivan"), ("Jabušlje 1", None), (None, None)])
def test_clean_neighbourhood_name(raw, name):
    assert clean_neighbourhood_name(raw) == name


def test_neighbourhood_units_polygon_then_nearest_point():
    # degrees near 43.85 N: 0.01 lon ~ 0.8 km, 0.01 lat ~ 1.1 km
    bounds = gpd.GeoDataFrame({
        "name": ["MZ Velika", "MZ Mala", "Grad"],
        "admin_level": ["8", "8", "9"],
        "geometry": [box(18.00, 43.80, 18.10, 43.90), box(18.00, 43.80, 18.02, 43.82), box(18.2, 43.8, 18.4, 43.9)],
    }, crs="EPSG:4326")
    places = gpd.GeoDataFrame({"name": ["Skenderija", "Daleko"]},
                              geometry=[Point(18.305, 43.85), Point(18.60, 43.85)], crs="EPSG:4326")
    pts = gpd.GeoSeries([Point(18.01, 43.81), Point(18.05, 43.85), Point(18.30, 43.85), Point(18.39, 43.85),
                         Point(18.55, 43.85)], crs="EPSG:4326")
    city = pd.Series(["X", "X", "Grad", "Grad", None])
    name, source = neighbourhood_units(pts, bounds, places, city)
    assert name.tolist() == ["Mala",            # the smallest polygon that contains it
                             "Velika",
                             "Skenderija",      # "Grad" is the POI's own city: the nearest point (0.4 km) instead
                             None,              # 6.8 km from Skenderija: too far
                             None]              # "Daleko" is 4 km away
    assert source.tolist() == ["polygon", "polygon", "point", None, None]
