from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Mapping

import geopandas as gpd
import numpy as np
import pandas as pd

from geoir.data.dedup import CAT_KEYS, clean_attrs
from geoir.query.normalize import normalize_query
from geoir.utils import parse_tags

IN_PATH = Path("data/interim/pois_dedup.parquet")
BOUNDARIES_PATH = Path("data/interim/boundaries.parquet")
OUT_PATH = Path("data/processed/pois_v3.parquet")
EMBEDDINGS_PATH = Path("data/processed/pois_v3_embeddings.npy")
MODEL_NAME = "intfloat/multilingual-e5-base"

# ------------------------------------------------------------------------------------------ 2.3 location
ADMIN_LEVELS = {"entity": "4", "canton": "5", "city_unit": "6", "municipality": "7"}
NEIGHBOURS = ("RS", "HR", "ME")
CYR2LAT = dict(zip("абвгдђежзијклљмнњопрстћуфхцчџш",
                   ["a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m",
                    "n", "nj", "o", "p", "r", "s", "t", "ć", "u", "f", "h", "c", "č", "dž", "š"]))
CYRILLIC = re.compile(r"[Ѐ-ӿ]")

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
                  "street", "housenumber", "postcode", "city", "city_source", "canton", "entity", "opening_hours",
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


def bih_boundaries(bounds: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Named BiH administrative polygons: foreign units and units outside the country outline removed."""
    bounds = bounds[bounds.geometry.geom_type.isin(["Polygon", "MultiPolygon"]) & bounds["name"].notna()]
    bih = bounds[(bounds["admin_level"] == "2") & bounds["name"].str.contains("Bosna", na=False)].geometry.iloc[0]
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


def resolve_city(osm_city: pd.Series, admin: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """City from OSM addr:city when present, otherwise the spatial unit (level 6, else level 7)."""
    osm_city = osm_city.map(latin_admin_name)
    spatial = admin["city_unit"].fillna(admin["municipality"])
    city = osm_city.where(osm_city.notna(), spatial).astype(object)
    source = pd.Series(np.where(osm_city.notna(), "osm", np.where(city.notna(), "spatial", None)),
                       index=city.index, dtype=object)
    return city.where(city.notna(), None), source.where(source.notna(), None)


# --------------------------------------------------------------------------------------------- 2.4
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


def names_of(a: Mapping) -> tuple[str | None, list[str]]:
    name = a.get("name") if isinstance(a.get("name"), str) else None
    alias_keys = [k for k in a if k.startswith("name:")] + [k for k in NAME_KEYS if k in a]
    aliases = unique([v for k in alias_keys if isinstance(a.get(k), str) for v in split_values(a[k])])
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


def filters_of(a: Mapping) -> dict[str, str]:
    """Every attribute tag of this POI with a filter value, lowercased: yes/no and the multi-valued ones (wlan,
    only, outside, limited, customers, ...). Depends on this POI only, not on the rest of the data."""
    out = {}
    for k, v in a.items():
        if isinstance(v, str) and is_attribute_key(k):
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
    """Name, aliases, categories, key tags and positive yes-features (no location), each part normalized like a
    query; a part equal to an earlier one after normalization is dropped."""
    cats = [a[k].split(";")[0].strip() for k in CAT_KEYS if isinstance(a.get(k), str) and a[k] != "yes"]
    if not cats:
        cats = [k for k in CAT_KEYS if a.get(k) == "yes"]
    parts = [name, *aliases, *(c.replace("_", " ") for c in cats)]
    for k in KEY_TAGS:
        if isinstance(a.get(k), str):
            vals = split_values(a[k])
            parts += [v.replace("_", " ") for v in vals] if k in ENUM_TAGS else vals
    parts += [k.replace("_", " ").replace(":", " ") for k, v in flt.items() if v == "yes" and k not in TEXT_SKIP]
    normalized = (normalize_query(p).clean for p in parts if isinstance(p, str) and p.strip())
    return " ".join(unique(normalized))



def build_table(gdf: gpd.GeoDataFrame, boundaries: gpd.GeoDataFrame, verbose: bool = True) -> gpd.GeoDataFrame:
    """Steps 2.1-2.5: the deduplicated POIs (with `merged_ids`) -> the search table, OUTPUT_COLUMNS."""
    log = print if verbose else (lambda *a, **k: None)
    attrs = {idx: clean_attrs(row) for idx, row in gdf.iterrows()}                      # 2.1
    rep_pt = representative_points(gdf.geometry)                                        # 2.2
    admin = admin_units(rep_pt, bih_boundaries(boundaries))                             # 2.3
    osm_city = pd.Series({i: a.get("addr:city") for i, a in attrs.items()}, dtype=object)
    admin["city"], admin["city_source"] = resolve_city(osm_city, admin)
    log(f"location: entity {admin['entity'].notna().mean():.1%}, canton {admin['canton'].notna().mean():.1%}, "
        f"city {admin['city'].notna().mean():.1%} ({admin['city_source'].value_counts().to_dict()})")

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
        **{c: admin[c] for c in ("city", "city_source", "canton", "entity")})
    out = gpd.GeoDataFrame(table, geometry=gdf.geometry, crs=gdf.crs)[OUTPUT_COLUMNS].reset_index(drop=True)

    n_words = out["nlp_text"].str.split().str.len()
    n_keys = len({k for s in out["filters"].dropna() for k in json.loads(s)})
    log(f"table: {out.shape[0]} rows x {out.shape[1]} columns; filter keys: {n_keys}, "
        f"POIs with filters: {out['filters'].notna().sum()}; nlp_text words: median {n_words.median():.0f}, "
        f"max {n_words.max()}, empty {(out['nlp_text'] == '').sum()}")
    return out



def embed(texts: Iterable[str], model=None, batch_size: int = 64) -> np.ndarray:
    """e5 passage embeddings ("passage: " + text), L2-normalized, float32, in input order. `model` is anything
    with a sentence-transformers `encode`; None loads MODEL_NAME."""
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME)
    emb = model.encode(["passage: " + t for t in texts], batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True)
    return np.asarray(emb, dtype=np.float32)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", type=Path, default=IN_PATH, help=f"deduplicated POIs (default {IN_PATH})")
    ap.add_argument("--boundaries", type=Path, default=BOUNDARIES_PATH,
                    help=f"admin boundaries from extract.py (default {BOUNDARIES_PATH})")
    ap.add_argument("--out", type=Path, default=OUT_PATH, help=f"output GeoParquet (default {OUT_PATH})")
    ap.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH,
                    help=f"output .npy (default {EMBEDDINGS_PATH})")
    ap.add_argument("--no-embeddings", action="store_true", help="write the table only")
    args = ap.parse_args(argv)

    for path, script in ((args.input, "python -m geoir.data.dedup"), (args.boundaries, "src/geoir/data/extract.py")):
        if not path.exists():
            raise SystemExit(f"{path} not found; run {script} first")
    table = build_table(gpd.read_parquet(args.input), gpd.read_parquet(args.boundaries))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out)
    print(f"Saved {args.out}")

    if not args.no_embeddings:
        emb = embed(table["nlp_text"])
        assert emb.shape[0] == len(table)
        np.save(args.embeddings, emb)
        print(f"Saved {args.embeddings} {emb.shape} (row order of {args.out})")


if __name__ == "__main__":
    main()
