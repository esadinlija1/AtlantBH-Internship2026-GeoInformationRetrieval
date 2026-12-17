"""Unit tests of geoir.retrieval.retrieval.GeoRetriever on a hand-made table with a fake embedding model."""
import json

import numpy as np
import pytest

from geoir.query.gazetteer import CityGazetteer
from geoir.query.parser import RuleBasedQueryParser
from geoir.retrieval.encoder import QueryEncoder
from geoir.retrieval.retrieval import GeoRetriever, SearchResponse


def test_city_filter_narrows_candidates(toy_retriever):
    r = toy_retriever.search("kafić u Mostaru", mode="bm25")
    assert r.diagnostics["city_filter"] == "applied" and r.total_candidates == 1
    assert r.ids == [3]


def test_unknown_city_in_table_falls_back_to_all_rows(toy_retriever, toy_table):
    r = toy_retriever.search("apoteka u Tuzli", mode="bm25")
    assert r.diagnostics["city_filter"] == "fallback" and r.total_candidates == len(toy_table)
    assert set(r.ids[:2]) == {4, 5}


def test_filters_rank_before_similarity(toy_retriever):
    # POI 1 has only one of the two filters, so it comes after POI 2 whatever the similarity
    r = toy_retriever.search("kafić sa baštom bez pušenja u Sarajevu", mode="semantic", top_k=3)
    assert r.parsed.filters == {"outdoor_seating": "yes", "smoking": "no"}
    assert r.ids[:2] == [2, 1]
    assert [h.matched_filters for h in r.hits[:2]] == [2, 1]
    assert r.hits[0].total_filters == 2 and r.hits[0].matched_filter_keys == ("outdoor_seating", "smoking")
    assert r.diagnostics["candidates_with_all_filters"] == 1


def test_open_24_7_virtual_filter(toy_retriever):
    r = toy_retriever.search("apoteka 24/7 u Sarajevu", mode="bm25")
    assert r.parsed.filters == {"opening_hours": "24/7"}
    assert r.ids[0] == 4 and r.hits[0].matched_filters == 1 and r.hits[1].matched_filters == 0


def test_card_payment_and_semicolon_values(toy_retriever):
    r = toy_retriever.search("pekara za ponijeti gdje se plaća karticom", mode="bm25", top_k=1)
    assert r.parsed.filters == {"takeaway": ["yes", "only"], "payment:cards_any": "yes"}
    assert r.ids == [6] and r.hits[0].matched_filters == 2


def test_hybrid_combines_scores(toy_retriever, toy_table):
    parsed = toy_retriever.parser.parse("kafic")
    cand = np.arange(len(toy_table))
    s = toy_retriever.similarity(parsed, cand, "hybrid", alpha=0.7)
    bm = s["bm25"]
    expected = 0.7 * s["semantic"] + 0.3 * (bm - bm.min()) / (bm.max() - bm.min())
    assert s["score"] == pytest.approx(expected, rel=1e-5)
    # alpha = 0 is pure normalized BM25, alpha = 1 pure cosine
    assert np.argsort(-toy_retriever.similarity(parsed, cand, "hybrid", 0.0)["score"])[0] == 1
    assert toy_retriever.similarity(parsed, cand, "hybrid", 1.0)["score"] == pytest.approx(s["semantic"])


def test_bm25_mode_does_not_touch_the_model(toy_table):
    lazy = GeoRetriever(toy_table, None, RuleBasedQueryParser(CityGazetteer.from_entries([])), QueryEncoder())
    r = lazy.search("apoteka", mode="bm25")
    assert set(r.ids[:2]) == {4, 5} and not lazy.encoder.is_loaded
    with pytest.raises(ValueError, match="needs embeddings"):
        lazy.search("apoteka", mode="semantic")


def test_response_fields_and_merged_ids(toy_retriever):
    r = toy_retriever.search("kafić u Mostaru", mode="hybrid", top_k=5)
    assert isinstance(r, SearchResponse) and r.mode == "hybrid"
    h = r.hits[0]
    assert (h.id, h.primary_name, h.city, h.merged_ids, h.all_ids) == (3, "Kafić C", "Mostar", (30, 31), (3, 30, 31))
    assert isinstance(h.similarity_score, float)
    json.dumps(r.to_dict(), ensure_ascii=False)          # API-ready


def test_top_k_and_argument_checks(toy_retriever, toy_table):
    assert len(toy_retriever.search("kafic", mode="bm25", top_k=2).hits) == 2
    assert len(toy_retriever.search("kafic", mode="bm25", top_k=100).hits) == len(toy_table)
    for kwargs in ({"mode": "dense"}, {"alpha": 1.5}, {"top_k": 0}):
        with pytest.raises(ValueError):
            toy_retriever.search("kafic", **kwargs)


def test_default_parser_uses_table_cities(toy_table):
    r = GeoRetriever(toy_table, None).search("apoteka u Sarajevu", mode="bm25")
    assert r.diagnostics["city_filter"] == "applied" and r.parsed.location.canonical_name == "Sarajevo"


def test_id_owner_maps_merged_ids(toy_retriever):
    owner = toy_retriever.id_owner()
    assert owner[30] == owner[31] == owner[3] == 3 and 99 not in owner


def test_embeddings_shape_is_checked(toy_table):
    with pytest.raises(ValueError, match="shape"):
        GeoRetriever(toy_table, np.zeros((2, 4)), RuleBasedQueryParser(CityGazetteer.from_entries([])))


def test_load_from_parquet_path(tmp_path, toy_retriever, toy_table):
    path = tmp_path / "pois.parquet"
    toy_table.assign(extra=1).to_parquet(path)
    r = GeoRetriever(path, None, toy_retriever.parser)
    assert "extra" not in r.table.columns and r.search("apoteka", mode="bm25").ids[0] in (4, 5)


def test_user_location_keeps_pois_within_radius(toy_table, bow_model):
    table = toy_table.copy()
    table.loc[table["id"] == 3, ["lat", "lon"]] = [43.34, 17.81]          # Mostar, ~70 km from the user
    retriever = GeoRetriever(table, bow_model.encode(list(table["nlp_text"])),
                             RuleBasedQueryParser(CityGazetteer.from_entries([])), QueryEncoder(model=bow_model))
    r = retriever.search("kafić", mode="bm25", user_lat=43.85, user_lon=18.41)
    assert r.diagnostics["city_filter"] == "radius" and r.diagnostics["radius_km"] == 15.0
    assert r.total_candidates == len(table) - 1 and 3 not in r.ids
    far = retriever.search("kafić", mode="bm25", user_lat=45.0, user_lon=15.0)
    assert far.diagnostics["city_filter"] == "radius_fallback" and far.total_candidates == len(table)
    assert retriever.search("kafić", mode="bm25").diagnostics["radius_km"] is None
