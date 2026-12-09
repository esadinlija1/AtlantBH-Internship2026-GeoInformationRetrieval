"""Merge the filled-in rows of a manual batch CSV into data/eval/dev_queries.json and test_queries.json.

* Rows with an empty `query` are ignored; stray whitespace and outer quotes around the query are stripped.
* Every row is validated (split, type, coordinates, expected_ids as a JSON list of POI ids that exist in
  pois_clean.parquet). An empty list `[]` is accepted for out-of-domain negative queries you add yourself.
  If any row is invalid, nothing is written.
* Rows whose (query, lat, lon) already exists in either split, or earlier in the same CSV, are skipped
  (the query is compared case-insensitively, with whitespace collapsed).
* New entries get the next free `query_id` per split and type (e.g. dev-ent-16), plus
  `"source": "human_written"` and `"batch_seed": <seed>`.

Usage:  uv run python -m geoir.evaluation.merge_manual_batch --csv data/eval/manual_batch_<seed>.csv [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

from geoir.evaluation import generate_eval_set as g
from geoir.evaluation.prepare_manual_batch import (ABBR, BATCH_RE, CSV_COLUMNS, QUERY_TYPES, SPLIT_FILES,
                                                   load_existing, parse_ids)

QUOTES = "\"'“”„‟«»‹›‘’‚`"


def clean_query(s: str) -> str:
    s = s.strip()
    while len(s) >= 2 and s[0] in QUOTES and s[-1] in QUOTES:
        s = s[1:-1].strip()
    return re.sub(r"\s+", " ", s)


def dedup_key(query: str, lat, lon) -> tuple:
    r = lambda v: None if v is None else round(float(v), 6)
    return query.casefold(), r(lat), r(lon)


def parse_float(value: str, name: str) -> float | None:
    value = value.strip().replace(",", ".") if value else ""
    if not value:
        return None
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{name} is not a finite number")
    return x


def read_rows(path: Path, valid_ids, fallback_seed: int | None) -> tuple[list[dict], list[str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in CSV_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"error: {path.name} lacks columns {missing}")
    entries, errors = [], []
    for line, row in zip(range(2, len(df) + 2), df.to_dict("records")):   # line 1 is the header
        query = clean_query(row["query"])
        if not query:
            continue
        try:
            split, qtype = row["split"].strip(), row["type"].strip()
            if split not in SPLIT_FILES:
                raise ValueError(f"split must be one of {list(SPLIT_FILES)}, got {split!r}")
            if qtype not in QUERY_TYPES:
                raise ValueError(f"type must be one of {QUERY_TYPES}, got {qtype!r}")
            lat, lon = parse_float(row["lat"], "lat"), parse_float(row["lon"], "lon")
            radius = parse_float(row["radius_km"], "radius_km")
            if (lat is None) != (lon is None):
                raise ValueError("give both lat and lon, or neither")
            if lat is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError(f"coordinates out of range: {lat}, {lon}")
            if radius is not None and radius <= 0:
                raise ValueError("radius_km must be positive")
            ids = parse_ids(row["expected_ids"].strip() or "[]")
            unknown = [i for i in ids if i not in valid_ids]
            if unknown:
                raise ValueError(f"expected_ids not in pois_clean.parquet: {unknown}")
            if len(set(ids)) != len(ids):
                raise ValueError("expected_ids contains duplicates")
            seed_text = row["batch_seed"].strip()
            seed = int(seed_text) if seed_text else fallback_seed
            if seed is None:
                raise ValueError("batch_seed is empty and the file name carries no seed")
        except (ValueError, json.JSONDecodeError) as exc:
            errors.append(f"line {line}: {exc}  (query: {query!r})")
            continue
        entries.append({"split": split, "query_id": None, "type": qtype, "query": query, "lat": lat, "lon": lon,
                        "radius_km": radius, "expected_ids": ids, "source": "human_written", "batch_seed": seed})
    return entries, errors


def next_numbers(existing: dict[str, list[dict]]) -> dict[tuple[str, str], int]:
    """Highest number used so far per (split, type), from ids like dev-ent-15."""
    top = {}
    for split, entries in existing.items():
        for e in entries:
            m = re.fullmatch(rf"{split}-([a-z]+)-(\d+)", e.get("query_id") or "")
            if m:
                key = (split, m.group(1))
                top[key] = max(top.get(key, 0), int(m.group(2)))
    return top


def write_json(path: Path, entries: list[dict]):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", required=True, type=Path, help="filled manual_batch_<seed>.csv")
    ap.add_argument("--dry-run", action="store_true", help="validate and report, but do not write the splits")
    args = ap.parse_args(argv)
    if not args.csv.exists():
        sys.exit(f"error: {args.csv} not found")

    m = BATCH_RE.match(args.csv.name)
    valid_ids = set(pd.read_parquet(g.IN_PATH, columns=["id"]).id.astype(int))
    rows, errors = read_rows(args.csv, valid_ids, int(m.group(1)) if m else None)
    if errors:
        print(f"{len(errors)} invalid row(s) in {args.csv.name}; nothing was merged:")
        print("\n".join(f"  {e}" for e in errors))
        sys.exit(1)
    if not rows:
        print(f"no filled-in queries in {args.csv.name}; nothing to merge")
        return

    existing = load_existing()
    seen = {dedup_key(e["query"], e["lat"], e["lon"]): e["query_id"] for es in existing.values() for e in es}
    top = next_numbers(existing)
    added = {split: [] for split in SPLIT_FILES}
    skipped = []
    for r in rows:
        k = dedup_key(r["query"], r["lat"], r["lon"])
        if k in seen:
            skipped.append(f"{r['query']!r} (lat={r['lat']}, lon={r['lon']}) duplicates {seen[k]}")
            continue
        split = r.pop("split")
        num = top.get((split, ABBR[r["type"]]), 0) + 1
        top[(split, ABBR[r["type"]])] = num
        r["query_id"] = f"{split}-{ABBR[r['type']]}-{num:02d}"
        seen[k] = r["query_id"]
        added[split].append(r)

    for split, path in SPLIT_FILES.items():
        if added[split] and not args.dry_run:
            write_json(path, existing[split] + added[split])

    # summary
    verb = "would add" if args.dry_run else "added"
    print(f"{args.csv.name}: {len(rows)} filled row(s), {verb} {sum(map(len, added.values()))}, "
          f"skipped {len(skipped)} duplicate(s)")
    for s in skipped:
        print(f"  skipped: {s}")
    for split in SPLIT_FILES:
        for e in added[split]:
            neg = "  [negative: no expected ids]" if not e["expected_ids"] else ""
            print(f"  + {e['query_id']:12s} {e['query']!r}  -> {len(e['expected_ids'])} expected{neg}")

    table = []
    for split in SPLIT_FILES:
        for e in existing[split] + added[split]:
            table.append({"split": split, "type": e["type"], "new": e in added[split]})
    t = pd.DataFrame(table)
    summary = pd.concat({"added": t[t.new].groupby(["type", "split"]).size(),
                         "total": t.groupby(["type", "split"]).size()}, axis=1).fillna(0).astype(int)
    summary = summary.unstack("split", fill_value=0).reindex(QUERY_TYPES, fill_value=0)
    print("\n" + summary.to_string())
    totals = t.groupby("split").size()
    print("\nsplit totals: " + ", ".join(f"{s} {totals.get(s, 0)}" for s in SPLIT_FILES)
          + ("  (dry run: nothing written)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
