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


def evaluate_retriever(retriever: GeoRetriever, queries: Iterable[dict[str, Any]], mode: Mode = "hybrid",
                       ks: Sequence[int] = DEFAULT_KS, *, alpha: float = 0.7) -> EvalReport:
    """Run every query through `retriever.search(query, mode=mode, top_k=max(ks))` and score it."""
    ks = tuple(sorted(set(ks)))
    names = metric_names(ks)
    owner = retriever.id_owner()
    rows = []
    for q in queries:
        start = time.perf_counter()
        user_lat, user_lon = q.get("user_lat", q.get("lat")), q.get("user_lon", q.get("lon"))
        resp = retriever.search(q["query"], mode=mode, top_k=max(ks), alpha=alpha, user_lat=user_lat, user_lon=user_lon)
        latency_ms = (time.perf_counter() - start) * 1000

        ranked = [h.all_ids for h in resp.hits]
        relevant = set(q["relevant_ids"])
        first = next((i for i, ids in enumerate(ranked, start=1) if relevant & set(ids)), None)
        row = {
            "query_id": q["query_id"], "query": q["query"], "category": q.get("category"), "tags": q.get("tags", []),
            "mode": mode, "city": resp.diagnostics["city"], "city_filter": resp.diagnostics["city_filter"],
            "n_filters": len(resp.parsed.filters), "filters": json.dumps(resp.parsed.filters, ensure_ascii=False),
            "residual": resp.parsed.residual_clean, "total_candidates": resp.total_candidates,
            "relevant_ids": sorted(relevant), "relevant_missing": sum(r not in owner for r in relevant),
            "retrieved_ids": [h.id for h in resp.hits], "top1_name": resp.hits[0].primary_name if resp.hits else None,
            "first_relevant_rank": first, "latency_ms": latency_ms,
        }
        for name in names:
            metric, k = name.split("@")
            row[name] = METRICS[metric](ranked, relevant, int(k))
        rows.append(row)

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
