"""Prepare a batch of ground-truth slots for human-written evaluation queries.

Writes data/eval/manual_batch_<seed>.csv with one row per slot. The ground truth (`expected_ids`) comes
from the generators in `generate_eval_set.py`; the `query` column is left empty for a person to fill in, guided
by the `hint` column. Fill the CSV, then run `merge_manual_batch.py` to append the queries to the splits.

Seeds
-----
* Without --seed, a seed in [100000, 999999] is drawn from the OS CSPRNG (`secrets`) and redrawn until it is
  not used by any manual_batch_<seed>.csv under data/eval/ (archived sub-folders included) and by no
  `batch_seed` stored in dev_queries.json / test_queries.json.
* --seed N reproduces a past batch. It fails if manual_batch_N.csv already exists, unless --force is given
  (a CSV that already holds written queries is first copied to manual_batch_N.csv.bak).

Determinism: the POIs are sorted by `id`, no unordered set is iterated, and all randomness comes from
`random.Random(seed)`. The batch also depends on what it must avoid (existing queries and other batch CSVs,
leaving out the batch with the same seed), so the run prints a fingerprint of that exclusion state: the same
seed + the same fingerprint gives the same CSV.

Overlap with existing queries
-----------------------------
* entity-style slots (entity, Cyrillic entity) never target a POI id that appears in the expected_ids of any
  existing query or of another batch CSV;
* category slots (spatial, descriptive, English / Cyrillic category) never repeat an existing
  (type, place, intent/category, features) combination, nor an existing ground-truth list of the same type.
  Category ground truth cannot drop "used" POIs (that would make it wrong), so overlap is ruled out at
  the combination level.

`nlp_text` is never loaded (leakage rule from generate_eval_set.py).

Usage:  uv run python -m geoir.evaluation.prepare_manual_batch [--seed N] [--force] [--per-type 4]
            [--entity N] [--spatial N] [--descriptive N] [--cross-lingual N]   (counts are per split)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import secrets
import shutil
import sys
from pathlib import Path

import pandas as pd

from geoir.evaluation import generate_eval_set as g

EVAL_DIR = g.OUT_DIR
SPLIT_FILES = {"dev": EVAL_DIR / "dev_queries.json", "test": EVAL_DIR / "test_queries.json"}
QUERY_TYPES = list(g.N_PER_SPLIT)          # entity, spatial_category, descriptive, cross_lingual
ABBR = {"entity": "ent", "spatial_category": "spa", "descriptive": "des", "cross_lingual": "xl"}
TYPE_ALIASES = {"entity": ("ent",), "spatial_category": ("spatial", "spa"), "descriptive": ("des",),
                "cross_lingual": ("cross", "xl")}               # extra CLI flag names
CSV_COLUMNS = ["batch_seed", "split", "type", "hint", "query", "lat", "lon", "radius_km", "expected_ids"]
SEED_MIN, SEED_SPAN = 100_000, 900_000
BATCH_RE = re.compile(r"^manual_batch_(\d+)\.csv$")
KEY_TAG_RE = re.compile(r"\[key: ([^\]]*)\]\s*$")
EN_RE = re.compile(r"(?:where can I find )?(?P<x>.+?) (?:in|near|around) (?P<p>.+?)(?: city centre)?")


# --------------------------------------------------------------------------------------------- I/O helpers
def load_split(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def load_existing() -> dict[str, list[dict]]:
    return {split: load_split(path) for split, path in SPLIT_FILES.items()}


def rel(p: Path) -> str:
    return p.relative_to(g.ROOT).as_posix() if p.is_relative_to(g.ROOT) else str(p)


def batch_path(seed: int) -> Path:
    return EVAL_DIR / f"manual_batch_{seed}.csv"


def find_batch_csvs() -> dict[int, list[Path]]:
    """All manual_batch_<seed>.csv under data/eval/, including archive sub-folders."""
    found: dict[int, list[Path]] = {}
    for p in sorted(EVAL_DIR.rglob("manual_batch_*.csv")):
        m = BATCH_RE.match(p.name)
        if m:
            found.setdefault(int(m.group(1)), []).append(p)
    return found


def read_batch_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_ids(value) -> list[int]:
    ids = json.loads(value) if isinstance(value, str) else value
    if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        raise ValueError(f"expected_ids must be a JSON list of integers, got {value!r}")
    return sorted(ids)


# --------------------------------------------------------------------------------------------- seed choice
def choose_seed(requested: int | None, force: bool, csvs: dict[int, list[Path]], json_seeds: list[int]) -> int:
    if requested is not None:
        if not SEED_MIN <= requested < SEED_MIN + SEED_SPAN:
            print(f"note: seed {requested} is outside the auto-generated range [{SEED_MIN}, {SEED_MIN + SEED_SPAN - 1}]")
        if requested in csvs and not force:
            paths = ", ".join(rel(p) for p in csvs[requested])
            sys.exit(f"error: a batch for seed {requested} already exists ({paths}). "
                     f"Pass --force to overwrite it, or omit --seed to draw a new one.")
        if requested in json_seeds:
            print(f"note: seed {requested} already has merged queries in the splits; regenerating its slots "
                  f"(its own merged queries are not treated as overlap)")
        return requested
    taken = set(csvs) | set(json_seeds)
    while True:
        seed = secrets.randbelow(SEED_SPAN) + SEED_MIN       # OS CSPRNG, not a seeded PRNG
        if seed not in taken:
            return seed
        print(f"seed {seed} is already used, drawing another")


# --------------------------------------------------------------------------------------------- combination keys
def key_str(key: tuple) -> str:
    qtype, place, what, feats = key
    return "|".join([qtype, place, what, "+".join(feats)])


def parse_key_str(s: str) -> tuple | None:
    parts = s.split("|")
    if len(parts) != 4 or parts[0] not in QUERY_TYPES:
        return None
    return parts[0], parts[1], parts[2], tuple(f for f in parts[3].split("+") if f)


def _longest_word(query: str, words) -> str | None:
    hits = [w for w in words if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", query)]
    return max(hits, key=len) if hits else None


def key_from_template(e: dict) -> tuple | None:
    """Recover (type, place, intent/category, features) from a template-generated query; None if not one."""
    q, qtype = e.get("query") or "", e.get("type")
    if qtype == "spatial_category" and e.get("lat") is not None:
        city = next((c for c, v in g.CITIES.items()
                     if math.isclose(v[0], e["lat"]) and math.isclose(v[1], e["lon"])), None)
        word = _longest_word(q, sorted(g.SPATIAL_INTENTS))
        return (qtype, city, word, ()) if city and word else None
    if qtype == "descriptive":
        city = next((c for c, v in g.CITIES.items() if v[2] in q), None)
        forms = {}
        for cat in g.DESCRIPTIVE_CATS:
            forms[g.CAT_BS[cat]] = cat
            forms[g.accusative(g.CAT_BS[cat])] = cat
        word = _longest_word(q, sorted(forms))
        feats = tuple(name for name, (_, phrase) in g.FEATURES.items() if phrase in q)
        return (qtype, city, forms[word], feats) if city and word and feats else None
    if qtype == "cross_lingual":
        for word in g.CYR_CATEGORY:
            for city, v in g.CITIES.items():
                if q == f"{word} {v[4]}":
                    return qtype, city, word, ()
        m = EN_RE.fullmatch(q)
        if m and m["x"] in g.EN_INTENTS and m["p"] in g.TOWNS:
            return qtype, m["p"], m["x"], ()
    return None


# --------------------------------------------------------------------------------------------- exclusion state
class Exclusion:
    def __init__(self):
        self.poi_ids: set[int] = set()                        # ids in any existing ground truth
        self.keys: set[tuple] = set()                         # (type, place, what, features)
        self.ground_truths: set[tuple] = set()                # (type, *sorted expected ids)
        self.sources = {"split queries": 0, "batch CSV rows": 0, "combination keys": 0}

    def add(self, qtype: str, ids: list[int], key: tuple | None):
        self.poi_ids.update(ids)
        if ids:
            self.ground_truths.add((qtype, *sorted(ids)))
        if key:
            self.keys.add(key)

    def skip(self, key: tuple, ids) -> bool:
        return key in self.keys or (key[0], *sorted(int(i) for i in ids)) in self.ground_truths

    def fingerprint(self) -> str:
        payload = json.dumps([sorted(self.poi_ids), sorted(map(list, self.keys)), sorted(map(list, self.ground_truths))],
                             default=list)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]


def build_exclusion(existing: dict[str, list[dict]], csvs: dict[int, list[Path]], seed: int) -> Exclusion:
    ex = Exclusion()
    for split in sorted(existing):
        for e in existing[split]:
            if e.get("batch_seed") == seed:                  # reproducing this very batch
                continue
            ex.add(e["type"], [int(i) for i in e["expected_ids"]], key_from_template(e))
            ex.sources["split queries"] += 1
    for other_seed in sorted(csvs):
        if other_seed == seed:
            continue
        for path in csvs[other_seed]:
            for row in read_batch_rows(path):
                try:
                    ids = parse_ids(row.get("expected_ids") or "[]")
                except (ValueError, json.JSONDecodeError):
                    print(f"warning: unreadable expected_ids in {path.name}, row skipped for exclusion")
                    continue
                m = KEY_TAG_RE.search(row.get("hint") or "")
                ex.add(row.get("type", ""), ids, parse_key_str(m.group(1)) if m else None)
                ex.sources["batch CSV rows"] += 1
    ex.sources["combination keys"] = len(ex.keys)
    return ex


# --------------------------------------------------------------------------------------------- generation
def take_balanced(items: list[tuple], n: int, rng: random.Random) -> list[tuple]:
    """Round-robin over strata (in a seeded random order) until n items are taken."""
    by_stratum: dict[str, list[tuple]] = {}
    for item in items:
        by_stratum.setdefault(item[0], []).append(item)
    order = sorted(by_stratum)
    rng.shuffle(order)
    out = []
    while len(out) < n and any(by_stratum[s] for s in order):
        for s in order:
            if by_stratum[s] and len(out) < n:
                out.append(by_stratum[s].pop(0))
    return out


def generate(df: pd.DataFrame, rng: random.Random, per_split: dict[str, int], ex: Exclusion) -> dict[str, list]:
    used_ids = set(ex.poi_ids)                                # generators add the POIs they target
    n = {t: 2 * per_split[t] for t in QUERY_TYPES}
    out = {}

    def fresh(item):                                          # entity slots: no expected POI already in use
        return not any(i in ex.poi_ids for i in item[1]["expected_ids"])

    n_groups = len(g.ENTITY_GROUPS)
    items = g.gen_entity(df, rng, (math.ceil(n["entity"] / n_groups) + 1) * n_groups, used_ids)
    out["entity"] = take_balanced([it for it in items if fresh(it)], n["entity"], rng)

    n_cities = len(g.MAIN_CITIES)
    items = g.gen_spatial(df, rng, math.ceil(n["spatial_category"] / n_cities) * n_cities, skip=ex.skip)
    out["spatial_category"] = take_balanced(items, n["spatial_category"], rng)

    out["descriptive"] = g.gen_descriptive(df, rng, n["descriptive"], skip=ex.skip) if n["descriptive"] else []

    # English and Cyrillic category slots are drawn independently and can land on the same ground truth
    # ("hotels in Zenica" / "хотел у Зеници"); such a pair could end up split across dev and test, so a
    # repeated ground truth is excluded and the cross-lingual slots are drawn again.
    out["cross_lingual"], extra = [], set()
    for _ in range(10 if n["cross_lingual"] else 0):
        items = g.gen_cross_lingual(df, rng, n["cross_lingual"], set(used_ids),
                                    skip=lambda key, ids: ex.skip(key, ids) or tuple(sorted(ids)) in extra)
        items = [it for it in items if it[0] != "cyr_entity" or fresh(it)]
        seen, repeated = set(), set()
        for _, e in items:
            gt = tuple(e["expected_ids"])
            (repeated if gt in seen else seen).add(gt)
        out["cross_lingual"] = items
        if not repeated:
            break
        extra |= repeated

    short = {t: (len(out[t]), n[t]) for t in QUERY_TYPES if len(out[t]) != n[t]}
    if short:
        detail = ", ".join(f"{t}: asked {want // 2} per split, found only {got // 2}" for t, (got, want) in short.items())
        sys.exit(f"error: not enough unused candidates ({detail}). Lower the counts for those types "
                 f"(the maximum shown is approximate; it depends on the seed).")
    return out


# --------------------------------------------------------------------------------------------- hints
def poi_label(poi) -> str:
    return poi.category_label if isinstance(poi.category_label, str) else poi.primary_category


COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def poi_place(poi) -> str:
    town = g.nearest_town(poi.lat, poi.lon)
    if town:
        return town[0]
    name, (lat0, lon0, *_) = min(g.TOWNS.items(), key=lambda kv: g.haversine_km(poi.lat, poi.lon, *kv[1][:2]))
    km = g.haversine_km(poi.lat, poi.lon, lat0, lon0)
    bearing = math.degrees(math.atan2((poi.lon - lon0) * math.cos(math.radians(lat0)), poi.lat - lat0)) % 360
    near = f"{poi.city}, " if isinstance(poi.city, str) else ""
    return f"{near}~{km:.0f} km {COMPASS[round(bearing / 45) % 8]} of {name} ({poi.lat:.4f}, {poi.lon:.4f})"


def plural(k: int) -> str:
    return f"{k} POI" if k == 1 else f"{k} POIs"


def make_hint(stratum: str, e: dict, pois: pd.DataFrame) -> str:
    k = len(e["expected_ids"])
    if e["type"] == "entity" or stratum == "cyr_entity":
        # the target is the POI whose name the template used; all expected ids share that name
        poi = pois.loc[e["expected_ids"][0]]
        dup = f" (+{k - 1} same-name duplicate(s) within {g.ENTITY_SAME_RADIUS_KM:g} km)" if k > 1 else ""
        script = "Write it in Cyrillic. " if stratum == "cyr_entity" else ""
        kind = "CROSS-LINGUAL / Cyrillic entity" if stratum == "cyr_entity" else f"ENTITY ({stratum})"
        hint = (f"{kind}: the place \"{poi.primary_name}\" - {poi_label(poi)} - in/near {poi_place(poi)}. "
                f"{script}Search for this one place by name (paraphrase, partial name, no diacritics are all fine). "
                f"Ground truth: {plural(k)}{dup}.")
        return f"{hint} [key: entity|poi={poi.name}||]"

    key = key_from_template(e)
    if key is None:
        raise RuntimeError(f"cannot describe generated query {e['query']!r}")
    _, place, what, feats = key
    if e["type"] == "spatial_category":
        hint = (f"SPATIAL: any \"{what}\" within {e['radius_km']:g} km of the user, who stands in central {place} "
                f"({e['lat']}, {e['lon']}). The location comes from lat/lon: ask for it nearby, without naming the city.")
    elif e["type"] == "descriptive":
        phrases = " AND ".join(f"{f} (\"{g.FEATURES[f][1]}\")" for f in feats)
        hint = (f"DESCRIPTIVE: {g.CAT_BS[what]} ({what}) in {place} with {phrases}. lat/lon are empty, so the query "
                f"must name the city and describe every feature. Ground truth covers {g.CITY_RADIUS_KM:g} km around the centre.")
    elif stratum == "cyr_category":
        hint = (f"CROSS-LINGUAL / Cyrillic category: {what} ({g.CYR_CATEGORY[what]}) in {place} "
                f"(within {g.CITY_RADIUS_KM:g} km of the centre). Write it in Cyrillic and name the city.")
    else:
        urban = g.EN_INTENTS[what][1]
        radius = g.CITY_RADIUS_KM if urban else g.NATURE_RADIUS_KM
        hint = (f"CROSS-LINGUAL / English: {what} {'in' if urban else 'near'} {place} (within {radius:g} km). "
                f"Write it in English and name the place.")
    return f"{hint} Ground truth: {plural(k)}. [key: {key_str(key)}]"


# --------------------------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, help="reproduce a specific batch (default: fresh OS-random seed)")
    ap.add_argument("--force", action="store_true", help="overwrite manual_batch_<seed>.csv if it exists")
    ap.add_argument("--per-type", type=int, default=4,
                    help="default number of slots per query type, PER SPLIT (default 4; e.g. 4 -> 4 dev + 4 test)")
    counts = ap.add_argument_group("per-type counts (per split; each overrides --per-type)")
    for t in QUERY_TYPES:
        counts.add_argument(f"--{t.replace('_', '-')}", *(f"--{a}" for a in TYPE_ALIASES.get(t, ())),
                            type=int, dest=t, metavar="N", help=f"{t} slots per split")
    return ap.parse_args(argv)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    per_split = {t: getattr(args, t) if getattr(args, t) is not None else args.per_type for t in QUERY_TYPES}
    if any(v < 0 for v in per_split.values()) or not sum(per_split.values()):
        sys.exit("error: per-type counts must be >= 0 and not all zero")

    existing = load_existing()
    csvs = find_batch_csvs()
    json_seeds = sorted({int(e["batch_seed"]) for es in existing.values() for e in es if e.get("batch_seed") is not None})
    seed = choose_seed(args.seed, args.force, csvs, json_seeds)
    print(f"batch seed: {seed}" + ("" if args.seed is not None else "  (drawn from OS entropy)"))

    ex = build_exclusion(existing, csvs, seed)
    print(f"excluding {len(ex.poi_ids)} POI ids, {len(ex.keys)} combinations, {len(ex.ground_truths)} ground-truth "
          f"lists (from {ex.sources['split queries']} split queries, {ex.sources['batch CSV rows']} batch CSV rows); "
          f"exclusion fingerprint {ex.fingerprint()}")

    df = pd.read_parquet(g.IN_PATH, columns=g.COLUMNS)       # nlp_text is deliberately not loaded
    assert "nlp_text" not in df.columns
    df = df.sort_values("id", kind="mergesort").reset_index(drop=True)

    rng = random.Random(seed)
    generated = generate(df, rng, per_split, ex)
    pois = df.set_index("id")

    rows = []
    for qtype in QUERY_TYPES:
        items = generated[qtype]
        for stratum, e in items:
            e["_stratum"] = stratum
        dev, test = g.stratified_split(items, rng)
        for split, entries in (("dev", dev), ("test", test)):
            for e in entries:
                rows.append({"batch_seed": seed, "split": split, "type": qtype,
                             "hint": make_hint(e["_stratum"], e, pois), "query": "",
                             "lat": e["lat"], "lon": e["lon"], "radius_km": e["radius_km"],
                             "expected_ids": json.dumps(sorted(int(i) for i in e["expected_ids"]))})

    # sanity: nothing in this batch repeats itself or what it had to avoid
    tags = [KEY_TAG_RE.search(r["hint"]).group(1) for r in rows]
    assert len(set(tags)) == len(tags), "duplicate slot inside the batch"
    gts = [(r["type"], r["expected_ids"]) for r in rows]
    assert len(set(gts)) == len(gts), "two slots of the same type share a ground truth"
    for r, tag in zip(rows, tags):
        ids = json.loads(r["expected_ids"])
        key = parse_key_str(tag)
        assert ids and all(i in pois.index for i in ids)
        assert not (key and ex.skip(key, ids)), f"slot overlaps existing queries: {tag}"
        if r["type"] == "entity" or "Cyrillic entity" in r["hint"]:
            assert not any(i in ex.poi_ids for i in ids), f"entity slot reuses a POI: {tag}"

    out = batch_path(seed)
    if out.exists():                                         # only reachable with --force
        if any((r.get("query") or "").strip() for r in read_batch_rows(out)):
            backup = out.with_name(out.name + ".bak")
            shutil.copy2(out, backup)
            print(f"existing batch had written queries; backed up to {rel(backup)}")
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(out, index=False, encoding="utf-8-sig")

    print(f"\nwrote {rel(out)}: {len(rows)} slots")
    counts = pd.DataFrame(rows).groupby(["type", "split"]).size().unstack("split", fill_value=0).reindex(QUERY_TYPES, fill_value=0)
    print(counts.to_string())
    print(f"\nFill the empty `query` column, then run:\n"
          f"  uv run python -m geoir.evaluation.merge_manual_batch --csv {rel(out)}")


if __name__ == "__main__":
    main()
