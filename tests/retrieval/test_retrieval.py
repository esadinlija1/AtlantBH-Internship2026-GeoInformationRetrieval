"""Unit tests of geoir.retrieval.retrieval.GeoRetriever on a hand-made table with a fake embedding model."""
import json

import numpy as np
import pytest

from geoir.query.gazetteer import CityGazetteer
from geoir.query.parser import RuleBasedQueryParser
from geoir.retrieval.encoder import QueryEncoder
from geoir.retrieval.encoder import normalize_scores
from geoir.retrieval.retrieval import GeoRetriever, SearchResponse, _haversine_km, _wants_distance, fuse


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


def _original_search(r, query, mode, alpha=0.7, user_lat=None, user_lon=None, prox_weight=0.05, prox_tau_km=2.0):
    """The scoring of search() before score_components / fuse, written out: ids and similarity scores."""
    parsed = r.parser.parse(query)
    cand, _ = r.city_candidates(parsed, user_lat, user_lon)
    n_matched, _ = r.filter_matches(parsed, cand)
    sem_text = parsed.residual_clean if parsed.filters else query
    sem = r.embeddings[cand] @ r.encoder.encode_semantic(sem_text) if mode != "bm25" else None
    bm25 = r.bm25.score(parsed.residual_folded, cand) if mode != "semantic" else None
    sim = {"semantic": sem, "bm25": bm25}.get(mode)
    if mode == "hybrid":
        sim = alpha * sem + (1 - alpha) * normalize_scores(bm25, "minmax")
    final = sim
    if user_lat is not None and parsed.location is None:
        d = _haversine_km(user_lat, user_lon, r._lat[cand], r._lon[cand])
        final = sim + prox_weight * np.exp(-d / prox_tau_km)
    top = np.lexsort((-final, -n_matched))[:10]
    return [int(r._ids[cand[j]]) for j in top], [float(sim[j]) for j in top]


@pytest.mark.parametrize("mode", ["semantic", "bm25", "hybrid"])
@pytest.mark.parametrize("query, coords", [
    ("kafić sa baštom bez pušenja u Sarajevu", (None, None)), ("kafić", (None, None)), ("apoteka 24/7", (None, None)),
    ("kafić", (43.85, 18.41)), ("pekara", (43.8, 18.4)),
])
def test_default_fusion_gives_the_original_ranking(toy_retriever, mode, query, coords):
    r = toy_retriever.search(query, mode=mode, user_lat=coords[0], user_lon=coords[1])
    ids, scores = _original_search(toy_retriever, query, mode, user_lat=coords[0], user_lon=coords[1])
    assert r.ids == ids
    assert [h.similarity_score for h in r.hits] == scores                  # exactly, not approx


def test_linear_sem_norm_rescales_the_cosine():
    c = {"semantic": np.array([0.80, 0.85, 0.90]), "bm25": np.array([3.0, 0.0, 0.0]), "dist_km": None}
    assert np.argmax(fuse(c, alpha=0.7)) == 0                              # raw cosine: minmax(BM25) dominates
    assert np.argmax(fuse(c, alpha=0.7, sem_norm="minmax")) == 2           # both in [0, 1]: cosine counts
    with pytest.raises(ValueError, match="sem_norm"):
        fuse(c, sem_norm="max")


def test_rrf_ranks_within_candidates_and_skips_zero_bm25():
    c = {"semantic": np.array([0.9, 0.8, 0.7, 0.6]), "bm25": np.array([0.0, 0.0, 5.0, 1.0]), "dist_km": None}
    got = fuse(c, "rrf", rrf_k=10)
    want = np.array([1 / 11, 1 / 12, 1 / 13 + 1 / 11, 1 / 14 + 1 / 12])
    assert got == pytest.approx(want)
    assert fuse({**c, "bm25": np.zeros(4)}, "rrf", rrf_k=10) == pytest.approx(1 / (10 + np.arange(1, 5)))


def test_rrf_distance_list_only_when_distance_matters():
    c = {"semantic": np.array([0.9, 0.8]), "bm25": np.array([0.0, 0.0]), "dist_km": np.array([5.0, 0.2])}
    assert np.argmax(fuse(c, "rrf", rrf_k=1, wants_distance=False)) == 0
    assert np.argmax(fuse(c, "rrf", rrf_k=1, wants_distance=True, rrf_dist_weight=1.5)) == 1   # nearer wins
    assert fuse(c, "rrf", rrf_k=1, wants_distance=True, rrf_dist_weight=0.0) == pytest.approx(
        fuse(c, "rrf", rrf_k=1))


def test_wants_distance_uses_the_parsed_near_intent(toy_retriever):
    p = toy_retriever.parser.parse
    assert _wants_distance(p("kafić"), 43.8, 18.4)                         # no city: distance always counts
    assert not _wants_distance(p("kafić u Sarajevu"), 43.8, 18.4)
    assert _wants_distance(p("najbliži kafić u Sarajevu"), 43.8, 18.4)
    assert not _wants_distance(p("kafić"), None, 18.4) and not _wants_distance(p("kafić"), float("nan"), 18.4)


def test_score_components_feed_fuse(toy_retriever):
    parsed = toy_retriever.parser.parse("kafić sa baštom")
    cand, _ = toy_retriever.city_candidates(parsed)
    comps = toy_retriever.score_components(parsed, cand, "kafić sa baštom", 43.8, 18.4)
    assert set(comps) == {"semantic", "bm25", "dist_km", "n_matched", "matched_keys"}
    assert len(comps["semantic"]) == len(comps["bm25"]) == len(comps["dist_km"]) == len(cand)
    assert comps["n_matched"].max() == 1
    assert toy_retriever.score_components(parsed, cand, mode="bm25")["semantic"] is None


def test_fuse_does_not_depend_on_the_scalar_type():
    c = {"semantic": np.array([0.8, 0.81], dtype=np.float32), "bm25": np.array([1.0, 0.0], dtype=np.float32),
         "dist_km": None}
    a, b = fuse(c, alpha=0.95), fuse(c, alpha=np.float64(0.95))
    assert a.dtype == b.dtype and np.array_equal(a, b)


def test_neighbourhood_query_keeps_the_pois_around_it(bow_model):
    import pandas as pd
    rows = [  # (id, name, text, city, neighbourhood, lat, lon)
        (1, "Kafić Sken", "kafic", "Sarajevo", "Skenderija", 43.8555, 18.4140),
        (2, "Kafić Sken 2", "kafic", "Sarajevo", "Skenderija", 43.8560, 18.4150),
        (3, "Kafić Marijin Dvor", "kafic", "Sarajevo", None, 43.8580, 18.4050),     # ~0.8 km, no neighbourhood
        (4, "Kafić Ilidža", "kafic", "Sarajevo", None, 43.8300, 18.3100),           # ~8.8 km
        (5, "Kafić Mostar", "kafic", "Mostar", None, 43.3400, 17.8100),
    ]
    table = pd.DataFrame([{"id": i, "primary_name": n, "primary_category": "cafe", "city": c, "neighbourhood": nb,
                           "lat": la, "lon": lo, "merged_ids": [], "filters": None, "opening_hours": None,
                           "nlp_text": t} for i, n, t, c, nb, la, lo in rows])
    r = GeoRetriever(table, bow_model.encode(list(table["nlp_text"])), encoder=QueryEncoder(model=bow_model))
    res = r.search("kafić na Skenderiji", mode="bm25")
    assert res.parsed.location.canonical_name == "Skenderija" and res.parsed.location.kind == "neighbourhood"
    assert res.diagnostics["city_filter"] == "neighbourhood_applied" and res.diagnostics["radius_km"] is None
    assert sorted(res.ids) == [1, 2]                       # by the neighbourhood column: POI 3 is near, but not in it
    city = r.search("kafić u Sarajevu", mode="bm25")
    assert city.diagnostics["city_filter"] == "applied" and sorted(city.ids) == [1, 2, 3, 4]

    # a table without the neighbourhood column: the POIs within the neighbourhood's radius instead
    gaz = r.parser.gazetteer
    bare = GeoRetriever(table.drop(columns="neighbourhood"), r.embeddings, RuleBasedQueryParser(gaz),
                        QueryEncoder(model=bow_model))
    res = bare.search("kafić na Skenderiji", mode="bm25")
    assert res.diagnostics["city_filter"] == "neighbourhood_radius" and res.diagnostics["radius_km"] == 1.5
    assert sorted(res.ids) == [1, 2, 3]
