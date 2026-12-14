"""Remove duplicate POIs (steps 1.1-1.7 of embedding_data_preparation.ipynb).

    python -m geoir.data.dedup        # data/interim/pois_extended.parquet -> data/interim/pois_dedup.parquet
    python -m geoir.data.dedup --input in.parquet --out out.parquet --reports data/interim/dedup_reports

The input is the POI table written by `geoir/data/extract.py` (pyrosm `get_pois` with the project filter).

Steps, applied in this order to the rows sorted by `version`, then `timestamp` (newest first, so the first row of
a group is the one kept unless a step says otherwise):

1.1 same geometry + identical content (tags and filled columns, metadata excluded) -> keep one row;
1.2 same geometry + compatible content (no shared key differs after Cyrillic -> Latin and casefolding) -> merge;
1.3 point inside a polygon + same name + same primary category -> merge the polygon into the point;
1.4 same `wikidata` id (not a brand id) within 1 km -> merge, a point kept over a polygon;
1.5 point within 25 m outside a polygon + same name + same primary category -> merge into the point;
1.6 shared phone/website (value on <= 30 rows) + within 50 m + same category + equal or contained name with
    the same numbers -> merge, a point kept over a polygon;
1.7 identical content within 10 m -> reported only, nothing is dropped.

A merge fills the kept row's empty columns and missing tags from the dropped row and records the dropped ids
in `merged_ids`. Every step returns a report table; `deduplicate` collects them by step name.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from geoir.utils import SKIP, build_attrs, parse_tags

IN_PATH = Path("data/interim/pois_extended.parquet")
OUT_PATH = Path("data/interim/pois_dedup.parquet")

# metadata describes the OSM record, not the object itself, so it is never compared
META = SKIP | {"match_check"}
HELPER = {"geom_key", "content_key", "merged_ids"}     # helper columns added by this module
CAT_KEYS = ["amenity", "shop", "tourism", "leisure", "historic", "healthcare", "office",
            "craft", "natural", "waterway", "railway", "public_transport", "aeroway"]
UTM_CRS = 32634                                         # UTM 34N, meters

WD_MAX_M = 1000          # 1.4: rows sharing a wikidata id further apart than this are left alone
NEAR_POLY_M = 25         # 1.5: how far outside its polygon a point may lie
CONTACT_MAX_M = 50       # 1.6: max distance between rows sharing a phone/website
CONTACT_MAX_ROWS = 30    # 1.6: a phone/website on more rows is a chain hotline, not a duplicate signal
NEAR_DUP_M = 10          # 1.7: identical content this close is reported

CYR = dict(zip("абвгдђежзијклљмнњопрстћуфхцчџш",
               ["a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m",
                "n", "nj", "o", "p", "r", "s", "t", "ć", "u", "f", "h", "c", "č", "dž", "š"]))


# --------------------------------------------------------------------------------------------- helpers
def clean_attrs(row) -> dict:
    """tags + filled columns, without metadata; strings stripped of surrounding whitespace."""
    d = {}
    for k, v in build_attrs(row).items():
        if k in META or k in HELPER:
            continue
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, str):
            v = v.strip()
            if not v:
                continue
        d[k] = v
    return d


def content_key(row) -> str:
    # sort_keys: the key order inside the tags JSON must not make a difference
    return json.dumps(clean_attrs(row), sort_keys=True, ensure_ascii=False, default=str)


def norm_val(v):
    """Cyrillic -> Latin + casefold, so that 'Јањач' and 'Janjač' are the same value."""
    if isinstance(v, str):
        return "".join(CYR.get(ch, ch) for ch in v.strip().casefold())
    return v


def compatible(a: dict, b: dict) -> bool:
    """No shared key has a different value."""
    return all(norm_val(a[k]) == norm_val(b[k]) for k in a.keys() & b.keys())


def text_key(s: pd.Series) -> pd.Series:
    """Normalized text for comparison; missing values become '' so they never match."""
    return s.map(lambda v: norm_val(v) if isinstance(v, str) else "")


def primary_category(df: pd.DataFrame) -> pd.Series:
    """Value of the first filled category key, in CAT_KEYS order; 'yes' says nothing about the type."""
    return df.reindex(columns=CAT_KEYS).replace("yes", np.nan).bfill(axis=1).iloc[:, 0]


def merge_rows(gdf: gpd.GeoDataFrame, keep, drops, content_cols: list[str]) -> gpd.GeoDataFrame:
    """Merge rows `drops` into row `keep` (index labels): fill missing columns and tags, record the dropped ids
    in merged_ids, then remove the dropped rows."""
    for d in drops:
        for c in content_cols:
            if pd.isna(gdf.at[keep, c]) and not pd.isna(gdf.at[d, c]):
                gdf.at[keep, c] = gdf.at[d, c]
        # on a shared key the kept row's value wins
        tags = {**parse_tags(gdf.at[d, "tags"]), **parse_tags(gdf.at[keep, "tags"])}
        gdf.at[keep, "tags"] = json.dumps(tags, ensure_ascii=False) if tags else None
        gdf.at[keep, "merged_ids"] = gdf.at[keep, "merged_ids"] + [gdf.at[d, "id"]] + gdf.at[d, "merged_ids"]
    return gdf.drop(index=drops)


def _content_cols(gdf: gpd.GeoDataFrame) -> list[str]:
    return [c for c in gdf.columns if c not in META | HELPER]


# --------------------------------------------------------------------------------------------- steps
def prepare(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add geom_key / content_key / merged_ids and sort so the most edited, newest row comes first."""
    gdf = gdf.copy()
    # normalize(): the same polygon written from a different start vertex/direction gets the same key
    gdf["geom_key"] = gdf.geometry.normalize().to_wkb()
    gdf["content_key"] = gdf.apply(content_key, axis=1)
    gdf["merged_ids"] = [[] for _ in range(len(gdf))]
    return gdf.sort_values(["version", "timestamp"], ascending=False)


def step_identical(gdf):
    """1.1 Same geometry + identical content -> keep the first row of each group."""
    keys = ["geom_key", "content_key"]
    first_id = gdf.groupby(keys, sort=False)["id"].transform("first")
    dropped = gdf[gdf["id"] != first_id]
    report = pd.DataFrame({"kept_id": first_id[dropped.index].to_numpy(), "dropped_id": dropped["id"].to_numpy()})
    merged = dropped.groupby(first_id[dropped.index])["id"].agg(list)
    gdf = gdf[gdf["id"] == first_id].copy()
    gdf["merged_ids"] = [m + merged.get(i, []) for i, m in zip(gdf["id"], gdf["merged_ids"])]
    return gdf, report


def step_compatible(gdf):
    """1.2 Same geometry + compatible content -> merge; groups with conflicting values stay separate."""
    content_cols = _content_cols(gdf)
    same_geom = gdf.duplicated("geom_key", keep=False)
    merges, kept_apart = [], []
    for _, grp in gdf[same_geom].groupby("geom_key", sort=False):    # already sorted by version, timestamp
        clusters = []
        for idx, row in grp.iterrows():
            a = clean_attrs(row)
            for cl in clusters:
                if compatible(cl["attrs"], a):
                    cl["attrs"] = {**a, **cl["attrs"]}                # values of the kept row take precedence
                    cl["drop"].append(idx)
                    break
            else:
                clusters.append({"keep": idx, "attrs": a, "drop": []})
        merges += [cl for cl in clusters if cl["drop"]]
        if len(clusters) > 1:
            a, b = (clean_attrs(r) for _, r in grp.head(2).iterrows())
            kept_apart.append({"ids": grp["id"].tolist(), "names": grp["name"].tolist(),
                               "differ_in": sorted(k for k in a.keys() & b.keys() if norm_val(a[k]) != norm_val(b[k]))})
    report = pd.DataFrame([{"kept_id": gdf.at[cl["keep"], "id"], "dropped_ids": [gdf.at[d, "id"] for d in cl["drop"]],
                            "name": gdf.at[cl["keep"], "name"]} for cl in merges],
                          columns=["kept_id", "dropped_ids", "name"])
    for cl in merges:
        gdf = merge_rows(gdf, cl["keep"], cl["drop"], content_cols)
    return gdf, report, pd.DataFrame(kept_apart, columns=["ids", "names", "differ_in"])


def step_point_in_polygon(gdf):
    """1.3 Point inside polygon + same name + same category -> merge the polygon into the point."""
    content_cols = _content_cols(gdf)
    gtype = gdf.geometry.geom_type
    pairs = (gpd.sjoin(gdf.loc[gtype == "Point", ["geometry"]],
                       gdf.loc[gtype.isin(["Polygon", "MultiPolygon"]), ["geometry"]], predicate="within")
             .reset_index(names="pt").rename(columns={"index_right": "poly"})[["pt", "poly"]])

    name_k, cat_k = text_key(gdf["name"]), text_key(primary_category(gdf))
    for side in ("pt", "poly"):
        pairs[f"id_{side}"] = gdf.loc[pairs[side], "id"].to_numpy()
        pairs[f"name_{side}"] = gdf.loc[pairs[side], "name"].to_numpy()
        pairs[f"cat_{side}"] = cat_k.loc[pairs[side]].to_numpy()
    same_name = ((name_k.loc[pairs["pt"]].to_numpy() == name_k.loc[pairs["poly"]].to_numpy())
                 & pairs["name_pt"].notna().to_numpy())
    same_cat = (pairs["cat_pt"] == pairs["cat_poly"]) & (pairs["cat_pt"] != "")

    match = pairs[same_name & same_cat]
    ambiguous = match.duplicated("poly", keep=False)    # several matching points in one polygon -> unclear which
    to_merge = match[~ambiguous]
    for pt, grp in to_merge.groupby("pt"):
        gdf = merge_rows(gdf, pt, grp["poly"].tolist(), content_cols)

    cols = ["id_pt", "id_poly", "name_pt", "name_poly", "cat_pt", "cat_poly"]
    review = pd.concat([match[ambiguous][cols].assign(reason="several points in polygon"),
                        pairs[same_name & ~same_cat][cols].assign(reason="same name, different category")])
    return gdf, to_merge[cols].reset_index(drop=True), review.reset_index(drop=True)


def step_wikidata(gdf):
    """1.4 Same wikidata id (not a brand id), within WD_MAX_M -> merge, keeping a point over a polygon."""
    content_cols = _content_cols(gdf)
    tags_dict = gdf["tags"].map(parse_tags)
    wikidata = tags_dict.map(lambda d: d.get("wikidata"))
    # a wikidata id that is also used as brand:wikidata identifies a chain, not one object
    brand_ids = set(tags_dict.map(lambda d: d.get("brand:wikidata")).dropna())
    wikidata = wikidata[wikidata.notna() & ~wikidata.isin(brand_ids)]
    shared = wikidata[wikidata.duplicated(keep=False)]

    utm = gdf.geometry.to_crs(UTM_CRS)
    is_point = gdf.geometry.geom_type == "Point"
    report = []
    for qid, idx in shared.groupby(shared).groups.items():
        # geometry distance: 0 when a point lies inside the polygon, unlike the distance between centroids
        max_d = max(a.distance(b) for a, b in itertools.combinations(utm.loc[idx], 2))
        decision = "merged" if max_d <= WD_MAX_M else "kept separate"
        report.append({"wikidata": qid, "ids": gdf.loc[idx, "id"].tolist(), "names": gdf.loc[idx, "name"].tolist(),
                       "osm_type": gdf.loc[idx, "osm_type"].tolist(), "max_dist_m": round(max_d),
                       "decision": decision})
        if decision == "merged":
            keep = next((i for i in idx if is_point[i]), idx[0])
            gdf = merge_rows(gdf, keep, [i for i in idx if i != keep], content_cols)
    report = pd.DataFrame(report, columns=["wikidata", "ids", "names", "osm_type", "max_dist_m", "decision"])
    return gdf, report.sort_values("max_dist_m").reset_index(drop=True)


def step_point_near_polygon(gdf):
    """1.5 Point within NEAR_POLY_M outside a polygon + same name + same category -> merge into the point."""
    content_cols = _content_cols(gdf)
    utm = gdf.geometry.to_crs(UTM_CRS)
    gtype = gdf.geometry.geom_type
    polys_buf = gpd.GeoDataFrame(geometry=utm[gtype.isin(["Polygon", "MultiPolygon"])].buffer(NEAR_POLY_M))
    near = (gpd.sjoin(gpd.GeoDataFrame(geometry=utm[gtype == "Point"]), polys_buf, predicate="within")
            .reset_index(names="pt").rename(columns={"index_right": "poly"})[["pt", "poly"]])
    near["dist_m"] = [utm[p].distance(utm[q]) for p, q in zip(near["pt"], near["poly"])]
    # points inside the polygon were handled in 1.3
    near = near[~np.array([utm[p].within(utm[q]) for p, q in zip(near["pt"], near["poly"])], dtype=bool)]

    name_k, cat_k = text_key(gdf["name"]), text_key(primary_category(gdf))
    pt_name, poly_name = name_k.loc[near["pt"]].to_numpy(), name_k.loc[near["poly"]].to_numpy()
    pt_cat, poly_cat = cat_k.loc[near["pt"]].to_numpy(), cat_k.loc[near["poly"]].to_numpy()
    match = near[(pt_name == poly_name) & (pt_name != "") & (pt_cat == poly_cat) & (pt_cat != "")].copy()
    ambiguous = match.duplicated("poly", keep=False) | match.duplicated("pt", keep=False)
    match["id_pt"] = gdf.loc[match["pt"], "id"].to_numpy()
    match["id_poly"] = gdf.loc[match["poly"], "id"].to_numpy()
    match["name"] = gdf.loc[match["pt"], "name"].to_numpy()
    match["category"] = cat_k.loc[match["pt"]].to_numpy()
    match["decision"] = np.where(ambiguous, "ambiguous (review)", "merged")

    for pt, poly in zip(match.loc[~ambiguous, "pt"], match.loc[~ambiguous, "poly"]):
        gdf = merge_rows(gdf, pt, [poly], content_cols)
    report = match[["id_pt", "id_poly", "name", "category", "dist_m", "decision"]].sort_values("dist_m").round(1)
    return gdf, report.reset_index(drop=True)


def norm_phone(p: str) -> str | None:
    """Digits only, without the country code and leading zeros: '+387 33 123-456' -> '33123456'."""
    d = re.sub(r"\D", "", p)
    d = re.sub(r"^(00387|387)", "", d).lstrip("0")
    return d if len(d) >= 7 else None


def norm_web(w: str) -> str | None:
    """'https://www.Example.ba/' -> 'example.ba'."""
    w = re.sub(r"^(https?://)?(www\.)?", "", w.strip().lower())
    return w.rstrip("/") or None


def similar_names(a: str, b: str) -> bool:
    """Equal or one contained in the other, and the same numbers ('Gazprom Tuzla 1' != 'Gazprom Tuzla 2')."""
    if not a or not b or not (a in b or b in a):
        return False
    return re.findall(r"\d+", a) == re.findall(r"\d+", b)


def _contact_values(gdf, i) -> set[tuple[str, str]]:
    """All normalized phone numbers and websites of row i (columns + tags)."""
    tags = parse_tags(gdf.at[i, "tags"])
    out = set()
    for key in ["phone", "contact:phone", "contact:mobile", "mobile"]:
        v = gdf.at[i, key] if key in gdf.columns else tags.get(key)
        if isinstance(v, str):
            out |= {("phone", n) for part in re.split(r"[;,/]", v) if (n := norm_phone(part))}
    for key in ["website", "contact:website", "url"]:
        v = gdf.at[i, key] if key in gdf.columns else tags.get(key)
        if isinstance(v, str) and (n := norm_web(v)):
            out.add(("website", n))
    return out


def step_shared_contact(gdf):
    """1.6 Shared phone/website + within CONTACT_MAX_M + same category + similar names -> merge."""
    content_cols = _content_cols(gdf)
    contacts = pd.DataFrame([(i, kind, val) for i in gdf.index for kind, val in _contact_values(gdf, i)],
                            columns=["idx", "kind", "value"])
    shared = contacts[contacts.duplicated("value", keep=False)]

    utm = gdf.geometry.to_crs(UTM_CRS)
    name_k, cat_k = text_key(gdf["name"]), text_key(primary_category(gdf))
    cand = []
    for value, idx in shared.groupby("value")["idx"].apply(list).items():
        if len(idx) > CONTACT_MAX_ROWS:
            continue
        for a, b in itertools.combinations(sorted(set(idx)), 2):
            d = utm[a].distance(utm[b])
            if d <= CONTACT_MAX_M and cat_k[a] == cat_k[b] != "" and similar_names(name_k[a], name_k[b]):
                cand.append((a, b, value, d))
    cand = pd.DataFrame(cand, columns=["a", "b", "value", "dist_m"]).drop_duplicates(["a", "b"])
    cand = cand.assign(id_a=gdf.loc[cand["a"], "id"].to_numpy(), id_b=gdf.loc[cand["b"], "id"].to_numpy(),
                       name_a=gdf.loc[cand["a"], "name"].to_numpy(), name_b=gdf.loc[cand["b"], "name"].to_numpy(),
                       category=cat_k.loc[cand["a"]].to_numpy())

    is_point = gdf.geometry.geom_type == "Point"
    merged = []
    for a, b in zip(cand["a"], cand["b"]):
        if a not in gdf.index or b not in gdf.index:      # already merged through another pair
            merged.append(False)
            continue
        # keep a point over a polygon, otherwise the higher version / newer row (gdf order)
        keep, drop = (a, b) if (is_point[a], -gdf.index.get_loc(a)) >= (is_point[b], -gdf.index.get_loc(b)) else (b, a)
        gdf = merge_rows(gdf, keep, [drop], content_cols)
        merged.append(True)
    report = cand.assign(merged=merged)[["id_a", "id_b", "name_a", "name_b", "category", "value", "dist_m", "merged"]]
    return gdf, report.sort_values("dist_m").round(1).reset_index(drop=True)


def step_near_duplicates(gdf) -> pd.DataFrame:
    """1.7 Named rows with identical content within NEAR_DUP_M (not at the same point) -> report only."""
    gdf = gdf.copy()
    gdf["content_key"] = gdf.apply(content_key, axis=1)   # refresh after merging
    cand = gdf[gdf["name"].notna() & gdf.duplicated("content_key", keep=False)]
    p = gpd.GeoDataFrame(cand[["id", "name", "content_key"]],
                         geometry=cand.geometry.representative_point(), crs=gdf.crs).to_crs(UTM_CRS)
    pairs = gpd.sjoin(p, p.set_geometry(p.buffer(NEAR_DUP_M)), predicate="within")
    pairs = pairs[(pairs["id_left"] < pairs["id_right"]) & (pairs["content_key_left"] == pairs["content_key_right"])]
    pairs["dist_m"] = [p.geometry.loc[i].distance(p.geometry.loc[j]) for i, j in zip(pairs.index, pairs["index_right"])]
    return pairs[["id_left", "id_right", "name_left", "dist_m"]].sort_values("dist_m").round(1).reset_index(drop=True)


# --------------------------------------------------------------------------------------------- pipeline
def deduplicate(gdf: gpd.GeoDataFrame, verbose: bool = True) -> tuple[gpd.GeoDataFrame, dict[str, pd.DataFrame]]:
    """Run steps 1.1-1.7. Returns the deduplicated rows (with `merged_ids`, without the helper keys) and the
    report tables by name."""
    log = print if verbose else (lambda *a, **k: None)
    reports: dict[str, pd.DataFrame] = {}
    log(f"Loaded: {len(gdf)} rows")

    gdf = prepare(gdf)
    gdf, reports["1.1_identical"] = step_identical(gdf)
    log(f"1.1 same geometry, identical content: -{len(reports['1.1_identical'])} -> {len(gdf)}")

    n = len(gdf)
    gdf, reports["1.2_compatible"], reports["1.2_kept_apart"] = step_compatible(gdf)
    log(f"1.2 same geometry, compatible content: -{n - len(gdf)} -> {len(gdf)} "
        f"({len(reports['1.2_kept_apart'])} groups kept apart)")

    n = len(gdf)
    gdf, reports["1.3_point_in_polygon"], reports["1.3_review"] = step_point_in_polygon(gdf)
    log(f"1.3 point in polygon: -{n - len(gdf)} -> {len(gdf)} ({len(reports['1.3_review'])} pairs for review)")

    n = len(gdf)
    gdf, reports["1.4_wikidata"] = step_wikidata(gdf)
    log(f"1.4 shared wikidata id: -{n - len(gdf)} -> {len(gdf)}")

    n = len(gdf)
    gdf, reports["1.5_point_near_polygon"] = step_point_near_polygon(gdf)
    log(f"1.5 point near polygon: -{n - len(gdf)} -> {len(gdf)}")

    n = len(gdf)
    gdf, reports["1.6_shared_contact"] = step_shared_contact(gdf)
    log(f"1.6 shared phone/website: -{n - len(gdf)} -> {len(gdf)}")

    reports["1.7_near_duplicates"] = step_near_duplicates(gdf)
    log(f"1.7 near-duplicates for review: {len(reports['1.7_near_duplicates'])} pairs (nothing dropped)")

    assert gdf.geometry.notna().all() and "osm_type" in gdf.columns
    return gdf.drop(columns=["geom_key", "content_key"]), reports


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", type=Path, default=IN_PATH, help=f"POI GeoParquet from extract.py (default {IN_PATH})")
    ap.add_argument("--out", type=Path, default=OUT_PATH, help=f"output GeoParquet (default {OUT_PATH})")
    ap.add_argument("--reports", type=Path, default=None, help="folder for the per-step report CSVs (optional)")
    args = ap.parse_args(argv)

    if not args.input.exists():
        raise SystemExit(f"{args.input} not found; run src/geoir/data/extract.py first")
    gdf, reports = deduplicate(gpd.read_parquet(args.input))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(args.out)
    print(f"Saved {args.out}: {len(gdf)} rows")
    if args.reports:
        args.reports.mkdir(parents=True, exist_ok=True)
        for name, df in reports.items():
            df.to_csv(args.reports / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"Saved {len(reports)} reports to {args.reports}")


if __name__ == "__main__":
    main()
