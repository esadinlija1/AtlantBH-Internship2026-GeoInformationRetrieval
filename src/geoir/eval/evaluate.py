"""Evaluate a GeoRetriever on labelled queries: Hit / P / Recall / MRR / NDCG at k, latency, and slices.

    python -m geoir.eval.evaluate --queries data/eval/dev_queries.json --mode all
    python -m geoir.eval.evaluate --queries data/eval/test_queries.json --version v4 --mode hybrid --out-json r.json

From a notebook:

    from geoir.eval.evaluate import evaluate_retriever, load_eval_queries
    from geoir.retrieval import GeoRetriever
    retriever = GeoRetriever.from_version()          # latest version in data/processed
    report = evaluate_retriever(retriever, load_eval_queries("data/eval/dev_queries.json"), mode="hybrid")
    report.summary, report.by_slice, report.per_query

Query files are a JSON list of objects (or {"queries": [...]}) with `query` and `relevant_ids`; the older name
`expected_ids` is accepted too, as is `type` for `category`. Optional: `query_id`, `category`, `tags`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from geoir.eval.metrics import METRICS
from geoir.retrieval.encoder import MODES, Mode
from geoir.data.artifacts import PROCESSED_DIR
from geoir.retrieval.retrieval import GeoRetriever

DEFAULT_QUERIES = Path("data/eval/dev_queries.json")
DEFAULT_KS = (1, 5, 10)


@dataclass
class EvalReport:
    mode: Mode
    ks: tuple[int, ...]
    summary: dict[str, float]             # macro averages over queries, plus latency and counts
    by_slice: pd.DataFrame                # one row per slice (all, with_city, with_filters, category:..., ...)
    per_query: pd.DataFrame               # one row per query, for inspecting misses

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "ks": list(self.ks), "summary": self.summary,
                "by_slice": self.by_slice.reset_index().to_dict(orient="records"),
                "per_query": self.per_query.to_dict(orient="records")}


def metric_names(ks: Sequence[int]) -> list[str]:
    return [f"{name}@{k}" for k in ks for name in METRICS]


# --------------------------------------------------------------------------------------------- loading
def load_eval_queries(path: str | Path) -> list[dict[str, Any]]:
    """Read a query file; every query gets `query_id`, `query`, `relevant_ids`, `category` and `tags`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("queries", data)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of queries or {{'queries': [...]}}")

    queries = []
    for i, q in enumerate(data):
        if not isinstance(q, dict) or not isinstance(q.get("query"), str):
            raise ValueError(f"{path}: query #{i} has no 'query' text")
        relevant = q.get("relevant_ids", q.get("expected_ids"))
        if relevant is None:
            raise ValueError(f"{path}: query #{i} ({q['query']!r}) has no 'relevant_ids' / 'expected_ids'")
        tags = q.get("tags") or []
        queries.append({
            **q,
            "query_id": str(q.get("query_id", i)),
            "relevant_ids": [int(r) for r in (relevant if isinstance(relevant, list) else [relevant])],
            "category": q.get("category", q.get("type")),
            "tags": [tags] if isinstance(tags, str) else list(tags),
        })
    return queries


# --------------------------------------------------------------------------------------------- evaluation
def _slices(per_query: pd.DataFrame) -> dict[str, pd.Series]:
    out = {"all": pd.Series(True, index=per_query.index),
           "with_city": per_query["city"].notna(), "without_city": per_query["city"].isna(),
           "with_filters": per_query["n_filters"] > 0, "without_filters": per_query["n_filters"] == 0}
    for cat in sorted(per_query["category"].dropna().unique()):
        out[f"category:{cat}"] = per_query["category"] == cat
    for tag in sorted({t for ts in per_query["tags"] for t in ts}):
        out[f"tag:{tag}"] = per_query["tags"].apply(lambda ts, tag=tag: tag in ts)
    return out


def _user_coords(q: dict[str, Any]) -> tuple[Any, Any]:
    """The user's location of an eval query: `user_lat` / `user_lon`, else `lat` / `lon` (None if absent)."""
    return q.get("user_lat", q.get("lat")), q.get("user_lon", q.get("lon"))


def _query_row(q: dict[str, Any], mode: str, parsed, city_filter: str, total_candidates: int,
               ranked: list[tuple[int, ...]], top1_name: Any, owner: dict[int, int], latency_ms: float,
               names: Sequence[str]) -> dict[str, Any]:
    """One per_query row: what the search did and the metrics of its ranked list (each entry: id + merged ids)."""
    relevant = set(q["relevant_ids"])
    first = next((i for i, ids in enumerate(ranked, start=1) if relevant & set(ids)), None)
    row = {
        "query_id": q["query_id"], "query": q["query"], "category": q.get("category"), "tags": q.get("tags", []),
        "mode": mode, "city": parsed.location.canonical_name if parsed.location else None, "city_filter": city_filter,
        "n_filters": len(parsed.filters), "filters": json.dumps(parsed.filters, ensure_ascii=False),
        "residual": parsed.residual_clean, "total_candidates": total_candidates,
        "relevant_ids": sorted(relevant), "relevant_missing": sum(r not in owner for r in relevant),
        "retrieved_ids": [ids[0] for ids in ranked], "top1_name": top1_name,
        "first_relevant_rank": first, "latency_ms": latency_ms,
    }
    for name in names:
        metric, k = name.split("@")
        row[name] = METRICS[metric](ranked, relevant, int(k))
    return row


def _report(rows: list[dict[str, Any]], mode: str, ks: tuple[int, ...], names: Sequence[str]) -> EvalReport:
    per_query = pd.DataFrame(rows)
    if per_query.empty:
        raise ValueError("no queries to evaluate")
    by_slice = pd.DataFrame({
        name: {"n": int(mask.sum()), **per_query.loc[mask, names].mean().to_dict()}
        for name, mask in _slices(per_query).items() if mask.any()
    }).T
    by_slice["n"] = by_slice["n"].astype(int)
    by_slice.index.name = "slice"

    lat = per_query["latency_ms"]
    summary = {**per_query[names].mean().to_dict(),
               "n_queries": int(len(per_query)), "latency_ms_mean": round(float(lat.mean()), 2),
               "latency_ms_p50": round(float(lat.median()), 2), "latency_ms_p95": round(float(lat.quantile(0.95)), 2),
               "relevant_missing_from_table": int(per_query["relevant_missing"].sum())}
    return EvalReport(mode=mode, ks=ks, summary=summary, by_slice=by_slice, per_query=per_query)


def evaluate_retriever(retriever: GeoRetriever, queries: Iterable[dict[str, Any]], mode: Mode = "hybrid",
                       ks: Sequence[int] = DEFAULT_KS, *, alpha: float = 0.7, **search_params) -> EvalReport:
    """Run every query through `retriever.search(query, mode=mode, top_k=max(ks), ...)` and score it.
    `search_params` (fusion, rrf_k, sem_norm, prox_weight, radius_km, ...) go to `search` as they are."""
    ks = tuple(sorted(set(ks)))
    names = metric_names(ks)
    owner = retriever.id_owner()
    rows = []
    for q in queries:
        start = time.perf_counter()
        user_lat, user_lon = _user_coords(q)
        resp = retriever.search(q["query"], mode=mode, top_k=max(ks), alpha=alpha, user_lat=user_lat,
                                user_lon=user_lon, **search_params)
        latency_ms = (time.perf_counter() - start) * 1000
        rows.append(_query_row(q, mode, resp.parsed, resp.diagnostics["city_filter"], resp.total_candidates,
                               [h.all_ids for h in resp.hits], resp.hits[0].primary_name if resp.hits else None,
                               owner, latency_ms, names))
    return _report(rows, mode, ks, names)


# --------------------------------------------------------------------------------------------- fast grid search
@dataclass
class CachedQuery:
    """One query's parse, candidates and score components, computed once by `precompute`."""
    query: dict[str, Any]
    parsed: Any                           # ParsedQuery
    city_filter: str
    candidates: np.ndarray                # row indices into the retriever's table
    components: dict[str, Any]            # GeoRetriever.score_components output
    wants_distance: bool
    latency_ms: float                     # parse + place filter + filters + encoding + BM25


@dataclass
class FusionCache:
    """`precompute` output: the cached queries plus what is needed to turn rows into ranked ids."""
    entries: list[CachedQuery]
    mode: Mode
    bm25_norm: str
    ids: np.ndarray                       # POI id of each table row
    merged: list[tuple[int, ...]]         # merged ids of each table row
    names: np.ndarray                     # primary_name of each table row
    owner: dict[int, int]

    def __len__(self) -> int:
        return len(self.entries)


def precompute(retriever: GeoRetriever, queries: Iterable[dict[str, Any]], *, mode: Mode = "hybrid",
               radius_km: float = 15.0) -> FusionCache:
    """Parse, filter and score every query once (one encoding per query), for `evaluate_fused` / `grid_search`.

    The candidates and components are exactly the ones `retriever.search` would use with the same `radius_km`,
    so any fusion setting evaluated on the cache gives the ranking `search` would give with that setting."""
    from geoir.retrieval.retrieval import _wants_distance
    entries = []
    for q in queries:
        start = time.perf_counter()
        user_lat, user_lon = _user_coords(q)
        parsed = retriever.parser.parse(q["query"])
        candidates, city_filter = retriever.city_candidates(parsed, user_lat, user_lon, radius_km)
        comps = retriever.score_components(parsed, candidates, q["query"], user_lat, user_lon, mode=mode)
        entries.append(CachedQuery(query=q, parsed=parsed, city_filter=city_filter, candidates=candidates,
                                   components=comps, wants_distance=_wants_distance(parsed, user_lat, user_lon),
                                   latency_ms=(time.perf_counter() - start) * 1000))
    return FusionCache(entries=entries, mode=mode, bm25_norm=retriever.bm25_norm, ids=retriever._ids,
                       merged=retriever._merged, names=retriever.table["primary_name"].to_numpy(dtype=object),
                       owner=retriever.id_owner())


def _check_queries(cache: FusionCache, queries: Sequence[dict[str, Any]] | None) -> None:
    if queries is None:
        return
    got = [str(q["query_id"]) for q in queries]
    if got != [e.query["query_id"] for e in cache.entries]:
        raise ValueError("the queries are not the ones the cache was computed for (query_id order differs)")


def evaluate_fused(cache: FusionCache, queries: Sequence[dict[str, Any]] | None = None,
                   ks: Sequence[int] = DEFAULT_KS, *, mode: Mode | None = None, **fuse_params) -> EvalReport:
    """The metrics and slices of `evaluate_retriever`, from cached components: `fuse(**fuse_params)` over all of
    a query's candidates, ranked by (matched filters, fused score) like `search`, then cut to max(ks).
    `queries` (optional) must be the cached ones, in order; `latency_ms` is the cached search time plus fusion."""
    from geoir.retrieval.retrieval import fuse
    _check_queries(cache, queries)
    mode = mode or cache.mode
    if mode != cache.mode and cache.mode != "hybrid":
        raise ValueError(f"the cache was computed for mode {cache.mode!r}; it cannot evaluate {mode!r}")
    fuse_params = {"bm25_norm": cache.bm25_norm, **fuse_params}
    ks = tuple(sorted(set(ks)))
    names = metric_names(ks)
    top_k = max(ks)
    rows = []
    for e in cache.entries:
        start = time.perf_counter()
        comps = e.components
        score = fuse(comps, wants_distance=e.wants_distance, mode=mode, **fuse_params)
        order = np.lexsort((-score, -comps["n_matched"]))[:top_k]        # rank all candidates, then cut
        rows_ = e.candidates[order]
        ranked = [(int(cache.ids[r]), *cache.merged[r]) for r in rows_.tolist()]
        top1 = cache.names[rows_[0]] if len(rows_) else None
        latency_ms = e.latency_ms + (time.perf_counter() - start) * 1000
        rows.append(_query_row(e.query, mode, e.parsed, e.city_filter, len(e.candidates), ranked,
                               None if top1 is None or (isinstance(top1, float) and np.isnan(top1)) else top1,
                               cache.owner, latency_ms, names))
    return _report(rows, mode, ks, names)


def param_grid(**axes: Sequence[Any]) -> list[dict[str, Any]]:
    """Every combination of the given parameter values.

        >>> param_grid(fusion=["rrf"], rrf_k=[20, 60])
        [{'fusion': 'rrf', 'rrf_k': 20}, {'fusion': 'rrf', 'rrf_k': 60}]
    """
    keys = list(axes)
    return [dict(zip(keys, values)) for values in itertools.product(*(axes[k] for k in keys))]


def grid_search(cache: FusionCache, queries: Sequence[dict[str, Any]] | None, grid: Iterable[dict[str, Any]],
                ks: Sequence[int] = DEFAULT_KS, *, metrics: Sequence[str] = ("NDCG", "MRR", "Hit"),
                at: int | None = None, mode: Mode | None = None) -> pd.DataFrame:
    """One row per parameter combination of `grid` (dicts of `fuse` parameters), best NDCG@`at` first.

    Columns: the parameters, then `<metric>@<at>` over all queries, then `<metric>@<at> <category>` for every
    `category:` slice (the query type in dev_queries.json)."""
    at = at or max(ks)
    cols = [f"{m}@{at}" for m in metrics]
    rows = []
    for params in grid:
        report = evaluate_fused(cache, queries, ks, mode=mode, **params)
        bs = report.by_slice
        row = {**params, **{c: float(bs.at["all", c]) for c in cols}}
        for sl in bs.index:
            if sl.startswith("category:"):
                row.update({f"{c} {sl.split(':', 1)[1]}": float(bs.at[sl, c]) for c in cols})
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(cols, ascending=False, kind="mergesort").reset_index(drop=True)


def compare_modes(retriever: GeoRetriever, queries: Sequence[dict[str, Any]], modes: Sequence[Mode] = MODES,
                  ks: Sequence[int] = DEFAULT_KS, *, alpha: float = 0.7) -> tuple[pd.DataFrame, dict[str, EvalReport]]:
    """Evaluate several modes on the same queries; returns a mode x metric table and the full reports."""
    reports = {m: evaluate_retriever(retriever, queries, m, ks, alpha=alpha) for m in modes}
    table = pd.DataFrame({m: r.summary for m, r in reports.items()}).T
    table.index.name = "mode"
    return table, reports


# --------------------------------------------------------------------------------------------- CLI
def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate the GeoIR retriever on labelled queries.")
    ap.add_argument("--queries", type=Path, default=DEFAULT_QUERIES, help=f"query JSON (default {DEFAULT_QUERIES})")
    ap.add_argument("--version", default=None, help="dataset version, e.g. v4 (default: latest with a manifest)")
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR, help=f"dataset folder (default {PROCESSED_DIR})")
    ap.add_argument("--dataset", type=Path, default=None, help="POI table file instead of --version")
    ap.add_argument("--embeddings", type=Path, default=None, help="embeddings file to go with --dataset")
    ap.add_argument("--use-prefix", action="store_true",
                    help='with --dataset: embeddings were built with "passage: " (v2, v3), so add "query: "')
    ap.add_argument("--mode", choices=[*MODES, "all"], default="hybrid")
    ap.add_argument("--alpha", type=float, default=0.7, help="semantic weight in hybrid mode (default 0.7)")
    ap.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS), help="cut-offs (default 1 5 10)")
    ap.add_argument("--model", default=None, help="sentence-transformers model id or folder (default e5-base)")
    ap.add_argument("--out-json", type=Path, default=None, help="write the full report(s) here")
    args = ap.parse_args(argv)

    modes: list[Mode] = list(MODES) if args.mode == "all" else [args.mode]
    needs_embeddings = any(m != "bm25" for m in modes)
    from geoir.retrieval.encoder import MODEL_NAME, QueryEncoder
    if args.dataset is not None:
        encoder = QueryEncoder(args.model or MODEL_NAME, use_prefix=args.use_prefix)
        retriever = GeoRetriever(args.dataset, args.embeddings if needs_embeddings else None, encoder=encoder)
        source = str(args.dataset)
    else:
        retriever = GeoRetriever.from_version(args.version, args.processed_dir, load_embeddings=needs_embeddings,
                                              model_name=args.model)
        source = f"version {retriever.version}"
    queries = load_eval_queries(args.queries)
    print(f"{len(queries)} queries from {args.queries}; {len(retriever)} POIs from {source}")

    table, reports = compare_modes(retriever, queries, modes, args.ks, alpha=args.alpha)
    top_k = max(args.ks)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print("\n=== summary ===")
        print(table.drop(columns=["n_queries"]).round(4).to_string())
        for mode, report in reports.items():
            cols = ["n", *[f"Hit@{k}" for k in report.ks], f"MRR@{top_k}", f"NDCG@{top_k}", f"Recall@{top_k}"]
            print(f"\n=== {mode}: by slice ===")
            print(report.by_slice[cols].to_string())

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"queries": str(args.queries), "dataset": source, "alpha": args.alpha,
                   "comparison": table.reset_index().to_dict(orient="records"),
                   "reports": {m: r.to_dict() for m, r in reports.items()}}
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
                                 encoding="utf-8")
        print(f"\nsaved {args.out_json}")


if __name__ == "__main__":
    main()
