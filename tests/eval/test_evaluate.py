"""Unit tests of geoir.eval.evaluate on the hand-made retriever from tests/retrieval."""
import json

import pandas as pd
import pytest

from geoir.eval.evaluate import (compare_modes, evaluate_fused, evaluate_retriever, grid_search,
                                 load_eval_queries, main, param_grid, precompute)

QUERIES = [
    {"query": "kafić u Mostaru", "relevant_ids": [31], "category": "spatial"},          # merged id of POI 3
    {"query": "apoteka 24/7", "relevant_ids": [4], "category": "descriptive", "tags": ["24/7"]},
    {"query": "restoran", "relevant_ids": [999]},                                         # not in the table
]


def write(tmp_path, data, name="q.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_load_accepts_relevant_and_expected_ids(tmp_path):
    path = write(tmp_path, [{"query": "a", "relevant_ids": [1]},
                            {"query_id": "x", "query": "b", "expected_ids": [2, 3], "type": "entity", "tags": "t"}])
    qs = load_eval_queries(path)
    assert [q["query_id"] for q in qs] == ["0", "x"]
    assert qs[1]["relevant_ids"] == [2, 3] and qs[1]["category"] == "entity" and qs[1]["tags"] == ["t"]
    assert load_eval_queries(write(tmp_path, {"queries": [{"query": "a", "relevant_ids": 7}]}, "w.json"))[0][
        "relevant_ids"] == [7]


def test_load_rejects_queries_without_labels(tmp_path):
    with pytest.raises(ValueError, match="relevant_ids"):
        load_eval_queries(write(tmp_path, [{"query": "a"}]))


def test_evaluate_report(toy_retriever):
    qs = [{**q, "query_id": str(i), "tags": q.get("tags", [])} for i, q in enumerate(QUERIES)]
    report = evaluate_retriever(toy_retriever, qs, mode="bm25", ks=(1, 5))
    pq = report.per_query
    assert list(pq["Hit@1"]) == [1.0, 1.0, 0.0]                 # merged id 31 counts as finding POI 3
    assert list(pq["relevant_missing"]) == [0, 0, 1]
    assert pq.loc[0, "city"] == "Mostar" and pq.loc[1, "n_filters"] == 1
    assert report.summary["Hit@1"] == pytest.approx(2 / 3) and report.summary["n_queries"] == 3
    assert report.summary["relevant_missing_from_table"] == 1
    s = report.by_slice
    assert {"all", "with_city", "without_city", "with_filters", "without_filters", "category:spatial",
            "tag:24/7"} <= set(s.index)
    assert s.loc["with_city", "n"] == 1 and s.loc["without_filters", "Hit@5"] == 0.5
    json.dumps(report.to_dict())


def test_compare_modes(toy_retriever):
    table, reports = compare_modes(toy_retriever, [{**q, "query_id": "q", "tags": []} for q in QUERIES[:2]],
                                   ks=(1, 5))
    assert list(table.index) == ["bm25", "semantic", "hybrid"] and set(reports) == set(table.index)
    assert isinstance(table, pd.DataFrame) and "NDCG@5" in table.columns


def test_cli_bm25_writes_json(tmp_path, capsys, toy_table):
    dataset = tmp_path / "pois.parquet"
    toy_table.to_parquet(dataset)
    out = tmp_path / "report.json"
    main(["--queries", str(write(tmp_path, QUERIES)), "--dataset", str(dataset), "--embeddings",
          str(tmp_path / "missing.npy"), "--mode", "bm25", "--ks", "1", "5", "--out-json", str(out)])
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert set(payload["reports"]) == {"bm25"} and payload["reports"]["bm25"]["summary"]["n_queries"] == 3
    assert "=== summary ===" in capsys.readouterr().out


def _labelled():
    return [{**q, "query_id": str(i), "tags": q.get("tags", []), "category": q.get("category")}
            for i, q in enumerate(QUERIES)]


@pytest.mark.parametrize("params", [{}, {"fusion": "rrf", "rrf_k": 20}, {"alpha": 0.3, "sem_norm": "minmax"}])
def test_evaluate_fused_matches_evaluate_retriever(toy_retriever, params):
    queries = _labelled()
    direct = evaluate_retriever(toy_retriever, queries, "hybrid", **params)
    fused = evaluate_fused(precompute(toy_retriever, queries), queries, **params)
    cols = ["retrieved_ids", "first_relevant_rank", "Hit@10", "MRR@10", "NDCG@10", "city_filter", "top1_name"]
    pd.testing.assert_frame_equal(fused.per_query[cols], direct.per_query[cols])
    pd.testing.assert_frame_equal(fused.by_slice, direct.by_slice)


def test_grid_search_sorts_by_ndcg_and_splits_categories(toy_retriever):
    queries = _labelled()
    cache = precompute(toy_retriever, queries)
    grid = param_grid(alpha=[0.0, 1.0]) + param_grid(fusion=["rrf"], rrf_k=[20, 60])
    table = grid_search(cache, queries, grid)
    assert len(table) == 4 and list(table["NDCG@10"]) == sorted(table["NDCG@10"], reverse=True)
    assert {"NDCG@10 spatial", "MRR@10 descriptive", "Hit@10 spatial"} <= set(table.columns)
    with pytest.raises(ValueError, match="not the ones"):
        evaluate_fused(cache, queries[:2])
