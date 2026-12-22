from __future__ import annotations

import argparse
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import geopandas as gpd
import numpy as np
import pandas as pd

from geoir.data.artifacts import (PROCESSED_DIR, DatasetPaths, existing_versions, next_version, paths_for,
                                  sha256_file, write_manifest)
from geoir.data.dedup import CAT_KEYS, clean_attrs
from geoir.query.gazetteer import clean_place_name, place_key, preferred_spelling
from geoir.query.normalize import fold_diacritics, normalize_query
from geoir.resources import CATEGORY_LABELS_PATH, category_labels_sha256, labels_for
from geoir.retrieval.encoder import BM25_TOKENIZER, BM25Index
from geoir.utils import parse_tags

IN_PATH = Path("data/interim/pois_dedup.parquet")
BOUNDARIES_PATH = Path("data/interim/boundaries.parquet")
PLACES_PATH = Path("data/interim/places.parquet")
MODEL_NAME = "intfloat/multilingual-e5-base"
USE_PREFIX = False        # nlp_text and queries are embedded as they are, without e5 "passage: " / "query: "

# ------------------------------------------------------------------------------------------ 2.3 location
ADMIN_LEVELS = {"entity": "4", "canton": "5", "city_unit": "6", "municipality": "7"}
# neighbourhood polygons: admin level 8 (mjesne zajednice, e.g. in Sarajevo), 9 (naselja), 10 (MZ in Banja Luka)
NEIGHBOURHOOD_LEVELS = ("8", "9", "10")
NEIGHBOURHOOD_MAX_DISTANCE_M = 1000      # a POI outside every polygon takes the nearest place point this close
METRIC_CRS = "EPSG:32634"                # UTM 34N, metres
NEIGHBOURS = ("RS", "HR", "ME")
CYR2LAT = dict(zip("абвгдђежзијклљмнњопрстћуфхцчџш",
                   ["a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m",
                    "n", "nj", "o", "p", "r", "s", "t", "ć", "u", "f", "h", "c", "č", "dž", "š"]))
CYRILLIC = re.compile(r"[Ѐ-ӿ]")
# municipalities of Grad Sarajevo and Grad Istočno Sarajevo -> the city (level 6 already gives the city for POIs
# inside it; OSM addr:city sometimes names the municipality). Keys are gazetteer place keys (folded, letters only).
# The municipalities of Kanton Sarajevo outside the city (Ilidža, Vogošća, Hadžići, Ilijaš, Trnovo) and of the
# Istočno Sarajevo area with their own towns (Pale, Sokolac, Trnovo) keep their names.
CITY_OF_MUNICIPALITY = {
    **dict.fromkeys(["centarsarajevo", "novosarajevo", "starigradsarajevo", "novigradsarajevo"], "Sarajevo"),
    **dict.fromkeys(["istocnonovosarajevo", "istocnonovosarajeo", "istocnistarigrad", "istocnailidza"],
                    "Istočno Sarajevo"),
}

# ------------------------------------------------------------------------------------------ 2.4 / 2.5 fields
NAME_KEYS = ("alt_name", "old_name", "official_name", "short_name", "loc_name", "int_name", "reg_name")
FEATURE_SKIP = {"building", "area", "indoor", "layer", "disused", "abandoned", "historic", "landuse"}
TEXT_SKIP = {"access"}   # kept in filters, but carries no meaning as a word in nlp_text
KEY_TAGS = ["cuisine", "religion", "denomination", "sport", "clothes", "memorial", "historic:period",
            "museum", "brand", "operator"]
ENUM_TAGS = {"cuisine", "religion", "denomination", "sport", "clothes", "memorial", "historic:period", "museum"}
# filter values: yes / no and the OSM values that refine them (internet_access=wlan, smoking=outside,
# wheelchair=limited, takeaway=only, access=customers, ...); anything else on an attribute key (a name, a sub-type
# such as swimming_pool=outdoor, a time or a price) is not a filter value
YES_NO = frozenset({"yes", "no"})
EXTENDED_VALUES = frozenset({
    "only", "limited", "designated", "partial", "partially",                     # how much
    "customers", "permissive", "private", "permit", "destination", "delivery",   # who may use it
    "wlan", "wired", "terminal",                                                 # internet_access
    "outside", "separated", "isolated", "dedicated",                             # smoking
    "recommended", "required",                                                   # reservation
    "leashed", "unleashed", "donation",                                          # dog, fee
})
# keys whose values are names, descriptions or ownership, never filters (even where someone tagged them "yes";
# operator:type=private or ownership=private say who runs a place, not what it offers)
NOT_FILTER_KEYS = frozenset({"name", *NAME_KEYS, *KEY_TAGS, "source", "ownership"})

OUTPUT_COLUMNS = ["id", "osm_type", "primary_name", "aliases", "primary_category", "category_key", "lat", "lon",
                  "street", "housenumber", "postcode", "city", "city_source", "neighbourhood", "canton", "entity", "opening_hours",
                  "contact", "filters", "wikidata", "merged_ids", "nlp_text", "geometry"]


# --------------------------------------------------------------------------------------------- 2.2
def representative_points(geometry: gpd.GeoSeries) -> gpd.GeoSeries:
    """Points stay; any other geometry gets representative_point(), which always lies inside the shape."""
    is_point = geometry.geom_type == "Point"
    return geometry.where(is_point, geometry.representative_point())



def to_latin(s: str) -> str:
    return "".join(CYR2LAT[c.lower()].capitalize() if c.isupper() and c.lower() in CYR2LAT
                   else CYR2LAT.get(c, c) for c in s)


def latin_admin_name(name):
    """'Општина Пале (РС) / Opština Pale (RS)' -> 'Opština Pale (RS)'; 'Лопаре' -> 'Lopare';
    'Srednjobosanski kanton / Županija Središnja Bosna' -> 'Srednjobosanski kanton, Županija Središnja Bosna'."""
    if not isinstance(name, str):
        return name
    parts = [p.strip() for p in name.split("/") if p.strip()]
    if not parts:
        return None
    latin = [p for p in parts if not CYRILLIC.search(p)]
    return ", ".join(latin) if latin else to_latin(parts[0])


def is_foreign(tags) -> bool:
    """Units of neighbouring countries, clipped by the extract, can lie inside the BiH outline; their tags give
    them away."""
    t = parse_tags(tags)
    return (any(k.startswith(tuple(f"ref:{c}:" for c in NEIGHBOURS)) for k in t)
            or any(k.startswith("ISO3166") and str(v).startswith(NEIGHBOURS) for k, v in t.items()))


def bih_outline(bounds: gpd.GeoDataFrame):
    """The country polygon (admin level 2) of the boundaries."""
    level2 = bounds[(bounds["admin_level"] == "2") & bounds["name"].str.contains("Bosna", na=False)
                    & bounds.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    return level2.geometry.iloc[0]


def bih_boundaries(bounds: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Named BiH administrative polygons: foreign units and units outside the country outline removed."""
    bih = bih_outline(bounds)
    bounds = bounds[bounds.geometry.geom_type.isin(["Polygon", "MultiPolygon"]) & bounds["name"].notna()]
    foreign = bounds["tags"].map(is_foreign)
    return bounds[~foreign & bounds.geometry.representative_point().within(bih)]


def admin_units(points: gpd.GeoSeries, bounds: gpd.GeoDataFrame) -> pd.DataFrame:
    """Name of the admin unit of each level (ADMIN_LEVELS) that contains each point, in Latin script."""
    pts = gpd.GeoDataFrame(geometry=points, crs=points.crs)
    admin = pd.DataFrame(index=points.index)
    for col, level in ADMIN_LEVELS.items():
        polys = bounds.loc[bounds["admin_level"] == level, ["name", "geometry"]]
        joined = gpd.sjoin(pts, polys, how="left", predicate="within")
        admin[col] = joined[~joined.index.duplicated()]["name"].map(latin_admin_name)   # overlaps: first wins
    return admin


def clean_city_name(name) -> str | None:
    """A city or admin unit name as the gazetteer's canonical place name: Latin script, no administrative prefix
    (Grad / Općina / Opština / MZ), no entity mark in parentheses, first part of a ',' / '/' list; the
    municipalities of Grad Sarajevo and Grad Istočno Sarajevo become the city. None for postcodes and non-names.

        >>> [clean_city_name(n) for n in ["Grad Mostar", "Opština Pale (RS)", "Novi Grad", "Općina Novo Sarajevo"]]
        ['Mostar', 'Pale', 'Novi Grad', 'Sarajevo']

    Only a prefix followed by more words is removed, so "Gradačac", "Bosanska Gradiška" and "Novi Grad" stay.
    """
    cleaned = clean_place_name(latin_admin_name(name))
    if cleaned is None:
        return None
    return CITY_OF_MUNICIPALITY.get(place_key(cleaned), cleaned)


def unify_spellings(city: pd.Series) -> pd.Series:
    """One spelling per place (gazetteer place key): "Ilidza" / "Ilidža", "sarajevo" / "Sarajevo", "Banjaluka" /
    "Banja Luka" all become the spelling `preferred_spelling` picks, the one the gazetteer shows."""
    named = city.dropna()
    keys = named.map(place_key)
    spelling = {k: preferred_spelling(group.value_counts()) for k, group in named.groupby(keys)}
    return city.map(lambda c: spelling[place_key(c)] if isinstance(c, str) else None).astype(object)


def district_city(entity) -> str | None:
    """Brčko distrikt is an entity-level unit (admin level 4) with no level 6 / 7 inside: its city is Brčko.
    The other entities (Federacija BiH, Republika Srpska) are not cities."""
    if isinstance(entity, str) and "brcko" in fold_diacritics(entity.casefold()):
        return clean_city_name("Brčko")
    return None


def resolve_city(osm_city: pd.Series, admin: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """City from OSM addr:city when present, otherwise the spatial unit (level 6, else level 7, else Brčko for a
    POI in Brčko distrikt); all cleaned with `clean_city_name`, then spelled one way per place (`unify_spellings`)."""
    osm_city = osm_city.map(clean_city_name).astype(object)
    entity = admin["entity"] if "entity" in admin.columns else pd.Series(None, index=admin.index, dtype=object)
    spatial = (admin["city_unit"].map(clean_city_name)
               .fillna(admin["municipality"].map(clean_city_name))
               .fillna(entity.map(district_city)))
    city = unify_spellings(osm_city.where(osm_city.notna(), spatial))
    source = pd.Series(np.where(osm_city.notna(), "osm", np.where(city.notna(), "spatial", None)),
                       index=city.index, dtype=object)
    return city.where(city.notna(), None), source.where(source.notna(), None)


# --------------------------------------------------------------------------------------------- 2.4
# "Grbavica II", "Dobrinja IV": parts of one neighbourhood, which queries name without the number
_ROMAN_SUFFIX = re.compile(r"\s+(?:I|II|III|IV|V|VI|VII|VIII|IX|X)$")


def clean_neighbourhood_name(name) -> str | None:
    """Latin script, without "MZ" / "Mjesna zajednica" / "Mesna zajednica", quotes, "(…)" and a final Roman
    numeral: 'MZ "Bistrik"' -> 'Bistrik', 'Месна заједница Саставци' -> 'Sastavci', 'Grbavica II' -> 'Grbavica';
    None for names with digits."""
    cleaned = clean_place_name(latin_admin_name(name))
    return _ROMAN_SUFFIX.sub("", cleaned) if cleaned else cleaned


def neighbourhood_units(points: gpd.GeoSeries, bounds: gpd.GeoDataFrame, places: gpd.GeoDataFrame | None,
                        city: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Neighbourhood of each POI and where it came from ("polygon" / "point" / None).

    1. the smallest NEIGHBOURHOOD_LEVELS boundary or place polygon that contains the POI;
    2. otherwise the nearest place point within NEIGHBOURHOOD_MAX_DISTANCE_M (in METRIC_CRS).
    A unit with the POI's own city name (the level 9 "naselje Mostar" around the town) is not a neighbourhood and
    is skipped. `bounds` are BiH boundaries (`bih_boundaries`); `places` are extract.py places inside BiH."""
    pts = gpd.GeoDataFrame(geometry=points, crs=points.crs).to_crs(METRIC_CRS)
    city_key = city.map(place_key)
    name = pd.Series(None, index=points.index, dtype=object)
    source = pd.Series(None, index=points.index, dtype=object)

    def usable(joined: pd.DataFrame) -> pd.DataFrame:
        joined = joined[joined["nb"].notna()]
        return joined[joined["nb"].map(place_key) != city_key.reindex(joined.index)]

    polys = bounds.loc[bounds["admin_level"].isin(NEIGHBOURHOOD_LEVELS), ["name", "geometry"]]
    if places is not None:
        is_poly = places.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
        polys = pd.concat([polys, places.loc[is_poly, ["name", "geometry"]].to_crs(polys.crs)], ignore_index=True)
    polys = gpd.GeoDataFrame(polys.assign(nb=polys["name"].map(clean_neighbourhood_name)), crs=bounds.crs)
    polys = polys.dropna(subset=["nb"]).to_crs(METRIC_CRS)
    polys["area"] = polys.geometry.area
    if len(polys):
        inside = usable(gpd.sjoin(pts, polys[["nb", "area", "geometry"]], how="left", predicate="within"))
        best = inside.sort_values("area", kind="mergesort")
        best = best[~best.index.duplicated()]["nb"]                       # smallest containing unit
        name.loc[best.index], source.loc[best.index] = best, "polygon"

    if places is not None:
        pp = places[places.geometry.geom_type == "Point"]
        pp = gpd.GeoDataFrame({"nb": pp["name"].map(clean_neighbourhood_name)}, geometry=pp.geometry,
                              crs=places.crs).dropna(subset=["nb"]).to_crs(METRIC_CRS)
        rest = pts.loc[name.isna()]
        if len(pp) and len(rest):
            near = gpd.sjoin_nearest(rest, pp, how="inner", max_distance=NEIGHBOURHOOD_MAX_DISTANCE_M,
                                     distance_col="dist_m")
            near = usable(near).sort_values("dist_m", kind="mergesort")
            near = near[~near.index.duplicated()]["nb"]
            name.loc[near.index], source.loc[near.index] = near, "point"
    return name.where(name.notna(), None), source.where(source.notna(), None)


def split_values(v) -> list[str]:
    return [p.strip() for p in str(v).split(";") if p.strip()]


def unique(values: Iterable) -> list[str]:
    """First occurrence of each value, compared casefolded; empty values dropped."""
    seen, out = set(), []
    for v in values:
        if v and v.casefold() not in seen:
            seen.add(v.casefold())
            out.append(v)
    return out


def is_latin_script(text: str) -> bool:
    """True if every letter is Latin (with or without diacritics: č, ü, ø, ...); digits and punctuation pass."""
    return all(not ch.isalpha() or unicodedata.name(ch, "").startswith("LATIN") for ch in text)


def names_of(a: Mapping) -> tuple[str | None, list[str]]:
    """The name and the aliases (name:*, alt_name, ...). Only Latin-script aliases are kept: Cyrillic, Arabic,
    Chinese, ... translations are dropped (a Serbian Cyrillic alias is the Latin name again after
    transliteration). The name itself is kept in any script."""
    name = a.get("name") if isinstance(a.get("name"), str) else None
    alias_keys = [k for k in a if k.startswith("name:")] + [k for k in NAME_KEYS if k in a]
    aliases = unique([v for k in alias_keys if isinstance(a.get(k), str) for v in split_values(a[k])
                      if is_latin_script(v)])
    return name, [x for x in aliases if not name or x.casefold() != name.casefold()]


def category_of(a: Mapping) -> tuple[str | None, str | None]:
    """First CAT_KEYS tag with a real value; a generic '<key>=yes' only if nothing more specific exists."""
    for k in CAT_KEYS:
        v = a.get(k)
        if isinstance(v, str) and v != "yes":
            return k, v.split(";")[0].strip()
    for k in CAT_KEYS:
        if a.get(k) == "yes":
            return k, "yes"
    return None, None


def is_attribute_key(key: str) -> bool:
    return (key not in CAT_KEYS and key.split(":")[0] not in FEATURE_SKIP
            and key not in NOT_FILTER_KEYS and not key.startswith("name:") and not key.endswith(":type"))


def is_filter_value(value: str) -> bool:
    """yes / no / an EXTENDED_VALUES word, or a ';' list of them ("yes;only")."""
    parts = [p.strip() for p in value.split(";")]
    return all(p in YES_NO or p in EXTENDED_VALUES for p in parts)


def enum_values(value: str) -> list[str]:
    """An ENUM_TAGS value as a list of lowercase values, in order, without repeats: "Pizza;italian" ->
    ["pizza", "italian"]. A bare "yes" / "no" (cuisine=yes) names no value and is dropped."""
    values = (v.strip().lower() for v in value.split(";"))
    return list(dict.fromkeys(v for v in values if v and v not in YES_NO))


def filters_of(a: Mapping) -> dict[str, str | list[str]]:
    """The POI's filter tags. Depends on this POI only, not on the rest of the data.

    * attribute tags with a filter value, lowercased: yes/no and the multi-valued ones (wlan, only, outside,
      limited, customers, ...), kept as strings ("yes;only" stays one string);
    * ENUM_TAGS (cuisine, religion, sport, ...), always as a list of lowercase values, even for a single value,
      so every POI has the same shape: {"cuisine": ["pizza", "italian"]}, {"religion": ["muslim"]}.
    """
    out: dict[str, str | list[str]] = {}
    for k, v in a.items():
        if not isinstance(v, str):
            continue
        if k in ENUM_TAGS:
            if values := enum_values(v):
                out[k] = values
        elif is_attribute_key(k):
            v = v.strip().lower()
            if is_filter_value(v):
                out[k] = v
    return out


def contact_of(a: Mapping) -> dict:
    phones = unique([p for k in ("phone", "contact:phone", "mobile", "contact:mobile")
                     if isinstance(a.get(k), str) for p in split_values(a[k])])
    first = lambda *keys: next((a[k] for k in keys if isinstance(a.get(k), str)), None)
    out = {"phones": phones, "website": first("website", "contact:website", "url"),
           "email": first("email", "contact:email"),
           "facebook": first("contact:facebook", "facebook"), "instagram": first("contact:instagram")}
    return {k: v for k, v in out.items() if v}


# --------------------------------------------------------------------------------------------- 2.5
def nlp_text_of(a: Mapping, name: str | None, aliases: list[str], flt: Mapping[str, str]) -> str:
    """Name, aliases, categories, their Bosnian labels (geoir/resources/category_labels_bs.json), key tags and
    positive yes-features (no location), each part normalized like a query; a part equal to an earlier one
    after normalization is dropped."""
    cats = [a[k].split(";")[0].strip() for k in CAT_KEYS if isinstance(a.get(k), str) and a[k] != "yes"]
    if not cats:
        cats = [k for k in CAT_KEYS if a.get(k) == "yes"]
    parts = [name, *aliases, *(c.replace("_", " ") for c in cats)]
    # Bosnian labels of the category, unless all their words are already there ("Kafe bar Jaz" + "kafe bar")
    seen = {w for p in parts if isinstance(p, str) for w in normalize_query(p).folded.split()}
    parts += [lb for lb in labels_for(a) if not set(normalize_query(lb).folded.split()) <= seen]
    for k in KEY_TAGS:
        if isinstance(a.get(k), str):
            vals = split_values(a[k])
            parts += [v.replace("_", " ") for v in vals] if k in ENUM_TAGS else vals
    parts += [k.replace("_", " ").replace(":", " ") for k, v in flt.items() if v == "yes" and k not in TEXT_SKIP]
    normalized = (normalize_query(p).clean for p in parts if isinstance(p, str) and p.strip())
    return " ".join(unique(normalized))



def build_table(gdf: gpd.GeoDataFrame, boundaries: gpd.GeoDataFrame, verbose: bool = True,
                places: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
    """Steps 2.1-2.5: the deduplicated POIs (with `merged_ids`) -> the search table, OUTPUT_COLUMNS. `places`
    (extract.py places.parquet) adds the neighbourhood points; without it only polygons give a neighbourhood."""
    log = print if verbose else (lambda *a, **k: None)
    attrs = {idx: clean_attrs(row) for idx, row in gdf.iterrows()}                      # 2.1
    rep_pt = representative_points(gdf.geometry)                                        # 2.2
    bih_bounds = bih_boundaries(boundaries)
    admin = admin_units(rep_pt, bih_bounds)                                             # 2.3
    osm_city = pd.Series({i: a.get("addr:city") for i, a in attrs.items()}, dtype=object)
    admin["city"], admin["city_source"] = resolve_city(osm_city, admin)
    if places is not None:
        places = places[places.geometry.representative_point().within(bih_outline(boundaries))]
    admin["neighbourhood"], nb_source = neighbourhood_units(rep_pt, bih_bounds, places, admin["city"])
    log(f"location: entity {admin['entity'].notna().mean():.1%}, canton {admin['canton'].notna().mean():.1%}, "
        f"city {admin['city'].notna().mean():.1%} ({admin['city_source'].value_counts().to_dict()}), "
        f"neighbourhood {admin['neighbourhood'].notna().mean():.1%} ({nb_source.value_counts().to_dict()})")

    records = []
    for idx, a in attrs.items():                                                        # 2.4
        name, aliases = names_of(a)
        cat_key, cat_val = category_of(a)
        flt, contact = filters_of(a), contact_of(a)
        records.append({
            "primary_name": name,
            "aliases": aliases,
            "primary_category": None if cat_val is None else (cat_key if cat_val == "yes" else cat_val),
            "category_key": cat_key,
            "street": a.get("addr:street"), "housenumber": a.get("addr:housenumber"),
            "postcode": a.get("addr:postcode"),
            "opening_hours": a.get("opening_hours"),
            "contact": json.dumps(contact, ensure_ascii=False) if contact else None,
            "filters": json.dumps(flt, ensure_ascii=False) if flt else None,
            "wikidata": a.get("wikidata"),
            "nlp_text": nlp_text_of(a, name, aliases, flt),                             # 2.5
        })
    table = pd.DataFrame(records, index=gdf.index).assign(
        id=gdf["id"], osm_type=gdf["osm_type"], lat=rep_pt.y, lon=rep_pt.x, merged_ids=gdf["merged_ids"],
        **{c: admin[c] for c in ("city", "city_source", "neighbourhood", "canton", "entity")})
    out = gpd.GeoDataFrame(table, geometry=gdf.geometry, crs=gdf.crs)[OUTPUT_COLUMNS].reset_index(drop=True)

    n_words = out["nlp_text"].str.split().str.len()
    n_keys = len({k for s in out["filters"].dropna() for k in json.loads(s)})
    log(f"table: {out.shape[0]} rows x {out.shape[1]} columns; filter keys: {n_keys}, "
        f"POIs with filters: {out['filters'].notna().sum()}; nlp_text words: median {n_words.median():.0f}, "
        f"max {n_words.max()}, empty {(out['nlp_text'] == '').sum()}")
    return out



def embed(texts: Iterable[str], model=None, batch_size: int = 64) -> np.ndarray:
    """Embeddings of the texts as they are (no "passage: " prefix, like the queries in
    geoir.retrieval.encoder), L2-normalized, float32, in input order. `model` is anything with a
    sentence-transformers `encode`; None loads MODEL_NAME."""
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME)
    emb = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True)
    return np.asarray(emb, dtype=np.float32)


def build_bm25(table: pd.DataFrame) -> BM25Index:
    """BM25 index over nlp_text, tokenized with geoir.query.normalize.tokenize_for_bm25 (the query tokenizer),
    with the POI ids in row order."""
    return BM25Index.from_table(table, "nlp_text")


def filter_keys(table: pd.DataFrame) -> list[str]:
    return sorted({k for s in table["filters"].dropna() for k in json.loads(s)})


def build_manifest(version: str, table: pd.DataFrame, paths: DatasetPaths, inputs: Iterable[Path],
                   embeddings: np.ndarray | None, bm25: BM25Index | None) -> dict[str, Any]:
    """Description of one dataset version; written last, so a manifest means the version is complete."""
    def file_entry(path: Path) -> dict[str, Any]:
        return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}

    keys = filter_keys(table)
    return {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": MODEL_NAME,
        "use_prefix": USE_PREFIX,
        "normalize_embeddings": True,
        "row_count": int(len(table)),
        "columns": [c for c in OUTPUT_COLUMNS],
        "embedding_dim": None if embeddings is None else int(embeddings.shape[1]),
        "bm25": None if bm25 is None else {"k1": bm25.k1, "b": bm25.b, "tokenizer": BM25_TOKENIZER,
                                           "avgdl": round(bm25.avgdl, 4), "vocabulary_size": bm25.vocabulary_size},
        "category_labels": {"file": CATEGORY_LABELS_PATH.name, "sha256": category_labels_sha256()},
        "filter_keys": keys,
        "enum_filter_keys": [k for k in keys if k in ENUM_TAGS],
        "outputs": {"table": file_entry(paths.table),
                    "embeddings": file_entry(paths.embeddings) if embeddings is not None else None,
                    "bm25": file_entry(paths.bm25) if bm25 is not None else None},
        "inputs": {Path(p).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in inputs},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build a versioned POI search table, its embeddings, BM25 index "
                                             "and manifest from the deduplicated POIs.")
    ap.add_argument("--input", type=Path, default=IN_PATH, help=f"deduplicated POIs (default {IN_PATH})")
    ap.add_argument("--boundaries", type=Path, default=BOUNDARIES_PATH,
                    help=f"admin boundaries from extract.py (default {BOUNDARIES_PATH})")
    ap.add_argument("--places", type=Path, default=PLACES_PATH,
                    help=f"neighbourhood points from extract.py (default {PLACES_PATH}; skipped if missing)")
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR,
                    help=f"output folder (default {PROCESSED_DIR})")
    ap.add_argument("--version", default=None,
                    help="dataset version, e.g. v4 (default: the next unused vN in the output folder)")
    ap.add_argument("--overwrite", action="store_true", help="replace the files of an existing version")
    ap.add_argument("--no-embeddings", action="store_true", help="skip the embeddings")
    ap.add_argument("--no-bm25", action="store_true", help="skip the BM25 index")
    args = ap.parse_args(argv)

    for path, script in ((args.input, "python -m geoir.data.dedup"), (args.boundaries, "src/geoir/data/extract.py")):
        if not path.exists():
            raise SystemExit(f"{path} not found; run {script} first")
    version = args.version or next_version(args.processed_dir)
    paths = paths_for(version, args.processed_dir)
    if paths.existing() and not args.overwrite:
        raise SystemExit(f"version {version} already has files ({', '.join(p.name for p in paths.existing())}); "
                         f"pass --overwrite or another --version (existing: {', '.join(existing_versions(args.processed_dir))})")
    paths.manifest.unlink(missing_ok=True)          # an old manifest must not describe new, half-written files
    print(f"Dataset version {version} -> {args.processed_dir}")

    places = gpd.read_parquet(args.places) if args.places.exists() else None
    if places is None:
        print(f"{args.places} not found: neighbourhoods from polygons only (run extract.py for the points)")
    table = build_table(gpd.read_parquet(args.input), gpd.read_parquet(args.boundaries), places=places)
    paths.table.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(paths.table)
    print(f"Saved {paths.table}")

    bm25 = None
    if not args.no_bm25:
        bm25 = build_bm25(table)
        bm25.save(paths.bm25)
        print(f"Saved {paths.bm25} ({bm25.n_docs} documents, {bm25.vocabulary_size} terms, avgdl {bm25.avgdl:.2f})")

    emb = None
    if not args.no_embeddings:
        emb = embed(table["nlp_text"])
        assert emb.shape[0] == len(table)
        np.save(paths.embeddings, emb)
        print(f"Saved {paths.embeddings} {emb.shape} (row order of {paths.table.name})")

    inputs = (args.input, args.boundaries, *((args.places,) if places is not None else ()))
    manifest = build_manifest(version, table, paths, inputs, emb, bm25)
    write_manifest(manifest, paths.manifest)
    print(f"Saved {paths.manifest} ({len(manifest['filter_keys'])} filter keys)")


if __name__ == "__main__":
    main()
