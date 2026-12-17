"""Geo retrieval over a pois_v* table: parse -> city filter -> attribute filters -> similarity -> cascade ranking.

`GeoRetriever.search` runs, for one query:

1. `RuleBasedQueryParser.parse`: city, attribute filters and the residual text;
2. place filter (`diagnostics["city_filter"]`): if a city was recognized, the candidates are the rows whose
   `city` equals it, casefolded ("applied"; "fallback" to all rows if no row has that city). Otherwise, if the
   user's coordinates are given, the POIs within `radius_km` of them ("radius"; "radius_fallback" to all rows if
   none is that close). Otherwise all rows ("none");
3. attribute filters: for each candidate, how many of the parsed filters it satisfies (`matched_filters`, scored
   with `geoir.query.filters.filter_satisfied`, the same logic as `matches_poi`);
4. similarity of the residual text: cosine (semantic), BM25 (bm25), or alpha * cosine + (1 - alpha) * BM25
   scaled to [0, 1] over the candidates (hybrid);
5. ranking: by `matched_filters` descending, then by similarity descending, then by table order.

The retriever keeps no per-query state, so one instance can serve a notebook, `geoir.eval.evaluate` and an API.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from geoir.data.artifacts import PROCESSED_DIR, latest_version, paths_for, read_manifest
from geoir.query.filters import filter_satisfied, poi_tags
from geoir.query.gazetteer import CityGazetteer
from geoir.query.models import ParsedQuery
from geoir.query.normalize import fold_diacritics
from geoir.query.parser import RuleBasedQueryParser
from geoir.retrieval.encoder import MODES, BM25Index, Mode, QueryEncoder, ScoreNorm, normalize_scores

# columns a search needs; geometry and the other columns are not loaded from a path
TABLE_COLUMNS = ["id", "primary_name", "primary_category", "city", "lat", "lon", "merged_ids", "filters",
                 "opening_hours", "nlp_text"]


@dataclass(frozen=True)
class SearchHit:
    id: int
    primary_name: str | None
    primary_category: str | None
    city: str | None
    matched_filters: int                  # how many of the parsed filters this POI satisfies
    total_filters: int                    # len(parsed.filters)
    similarity_score: float               # cosine, BM25 or hybrid score, depending on the mode
    lat: float
    lon: float
    merged_ids: tuple[int, ...]           # OSM ids merged into this POI by geoir.data.dedup
    matched_filter_keys: tuple[str, ...] = ()

    @property
    def all_ids(self) -> tuple[int, ...]:
        """This POI's id followed by its merged ids: every id that counts as finding it."""
        return (self.id, *self.merged_ids)


@dataclass(frozen=True)
class SearchResponse:
    parsed: ParsedQuery
    mode: Mode
    total_candidates: int                 # rows left after the city filter
    hits: list[SearchHit]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def ids(self) -> list[int]:
        return [h.id for h in self.hits]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form (for an API response or a report)."""
        return asdict(self)


def _as_id_tuple(value: Any) -> tuple[int, ...]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ()
    if isinstance(value, str):
        value = json.loads(value) if value.strip() else []
    return tuple(int(v) for v in value)


EARTH_RADIUS_KM = 6371.0088


def _haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Great-circle distance in km from one point to many (degrees in, vectorized)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = p2 - p1, np.radians(lon2) - np.radians(lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _is_coordinate(value: Any) -> bool:
    return value is not None and not (isinstance(value, float) and np.isnan(value))


# words asking for what is close to the user, matched in the lowercased query without diacritics
PROXIMITY_WORDS = ("blizu", "najbliz", "u krugu", "okolini", "pored mene", "near", "closest", "nearest", "nearby",
                   "around")


def _wants_distance(raw_query: str, parsed: ParsedQuery, lat, lon) -> bool:
    """True if distance to the user should break ties: the user's location is known and the query names no city,
    or names one but asks for something near ("blizu", "najbliži", "nearby", ...)."""
    if lat is None or lon is None:
        return False
    if parsed.location is None:
        return True
    text = fold_diacritics(raw_query.lower())
    return any(w in text for w in PROXIMITY_WORDS)


def _none_if_missing(value: Any) -> Any:
    return None if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA else value


class GeoRetriever:
    """Search over a POI table (`geoir.data.prepare` output) and its passage embeddings.

    table:      DataFrame / GeoDataFrame, or a path to pois_v*.parquet;
    embeddings: (len(table), D) array in table order, a path to the .npy file, or None (bm25 only);
    parser:     None builds a RuleBasedQueryParser whose gazetteer comes from this table's `city` column, so a
                recognized city always has the spelling used by the city filter;
    encoder:    None creates a QueryEncoder (the model loads on the first semantic search);
    bm25_norm:  how BM25 scores are scaled to [0, 1] in hybrid mode.
    """

    def __init__(self, table: pd.DataFrame | str | Path, embeddings: np.ndarray | str | Path | None = None,
                 parser: RuleBasedQueryParser | None = None, encoder: QueryEncoder | None = None, *,
                 bm25: BM25Index | None = None, bm25_norm: ScoreNorm = "minmax"):
        if isinstance(table, (str, Path)):
            table = pd.read_parquet(table, columns=TABLE_COLUMNS)
        missing = [c for c in TABLE_COLUMNS if c not in table.columns]
        if missing:
            raise ValueError(f"table is missing columns {missing}")
        self.table = table.reset_index(drop=True)

        if isinstance(embeddings, (str, Path)):
            embeddings = np.load(embeddings)
        if embeddings is not None:
            embeddings = np.asarray(embeddings, dtype=np.float32)
            if embeddings.ndim != 2 or embeddings.shape[0] != len(self.table):
                raise ValueError(f"embeddings have shape {embeddings.shape}, expected ({len(self.table)}, D)")
        self.embeddings = embeddings

        self.parser = parser if parser is not None else RuleBasedQueryParser(CityGazetteer.from_frame(self.table))
        self.encoder = encoder if encoder is not None else QueryEncoder()
        self.bm25_norm = bm25_norm
        if bm25 is not None:
            if len(bm25) != len(self.table):
                raise ValueError(f"BM25 index has {len(bm25)} documents, the table {len(self.table)} rows")
            if bm25.ids is not None and bm25.ids != [int(i) for i in self.table["id"]]:
                raise ValueError("BM25 index ids are not the table ids in table order")
        self._bm25 = bm25

        # per-row values a search needs, prepared once
        self._city_key = self.table["city"].astype("string").str.casefold().fillna("").to_numpy(dtype=object)
        self._tags = [poi_tags(v) for v in self.table["filters"]]
        self._opening_hours = [v if isinstance(v, str) else None for v in self.table["opening_hours"]]
        self._ids = self.table["id"].astype("int64").to_numpy()
        self._merged = [_as_id_tuple(v) for v in self.table["merged_ids"]]
        self._lat = self.table["lat"].to_numpy(dtype=np.float64)
        self._lon = self.table["lon"].to_numpy(dtype=np.float64)
        self.version: str | None = None
        self.manifest: dict[str, Any] = {}

    @classmethod
    def from_files(cls, dataset: str | Path, embeddings: str | Path | None = None, **kwargs) -> "GeoRetriever":
        return cls(dataset, embeddings, **kwargs)

    @classmethod
    def from_version(cls, version: str | None = None, processed_dir: str | Path = PROCESSED_DIR, *,
                     load_embeddings: bool = True, load_bm25: bool = True, model_name: str | None = None,
                     **kwargs) -> "GeoRetriever":
        """Load dataset version `version` (default: the latest with a manifest) written by geoir.data.prepare.

        Embeddings and the saved BM25 index are used when present. The query encoder follows the manifest
        (`model_name`, `use_prefix`); a version without a manifest (v2, v3) is assumed to use the e5 prefixes.
        """
        version = version or latest_version(Path(processed_dir))
        if version is None:
            raise FileNotFoundError(f"no dataset version with a manifest in {processed_dir}; run geoir.data.prepare")
        paths = paths_for(version, Path(processed_dir))
        if not paths.table.exists():
            raise FileNotFoundError(f"{paths.table} not found")
        manifest = read_manifest(version, Path(processed_dir)) or {}
        if "encoder" not in kwargs:
            from geoir.retrieval.encoder import MODEL_NAME
            kwargs["encoder"] = QueryEncoder(model_name or manifest.get("model_name", MODEL_NAME),
                                             use_prefix=manifest.get("use_prefix", True))
        if load_bm25 and paths.bm25.exists() and "bm25" not in kwargs:
            try:
                kwargs["bm25"] = BM25Index.load(paths.bm25)
            except ValueError as e:                   # built with another tokenizer: rebuild from nlp_text
                warnings.warn(f"{paths.bm25.name} not used ({e}); the BM25 index is rebuilt on first use")
        embeddings = paths.embeddings if load_embeddings and paths.embeddings.exists() else None
        retriever = cls(paths.table, embeddings, **kwargs)
        retriever.version, retriever.manifest = version, manifest
        return retriever

    def __len__(self) -> int:
        return len(self.table)

    @property
    def bm25(self) -> BM25Index:
        """BM25 index over `nlp_text`, built on first use (about a second for 44k POIs)."""
        if self._bm25 is None:
            self._bm25 = BM25Index.from_table(self.table)
        return self._bm25

    def id_owner(self) -> dict[int, int]:
        """Every id in the table (own and merged) -> the id of the row that holds it."""
        owner = {}
        for own, merged in zip(self._ids.tolist(), self._merged):
            owner[own] = own
            for m in merged:
                owner.setdefault(m, own)
        return owner

    # ----------------------------------------------------------------------------------------- stages
    def city_candidates(self, parsed: ParsedQuery, user_lat: float | None = None, user_lon: float | None = None,
                        radius_km: float = 15.0) -> tuple[np.ndarray, str]:
        """Row indices left by the place filter, and what happened: "applied" / "fallback" (city named in the
        query), "radius" / "radius_fallback" (no city, user coordinates given) or "none"."""
        everything = np.arange(len(self.table))
        if parsed.location is not None:
            hit = np.flatnonzero(self._city_key == parsed.location.canonical_name.casefold())
            return (hit, "applied") if hit.size else (everything, "fallback")
        if _is_coordinate(user_lat) and _is_coordinate(user_lon):
            return self.spatial_candidates(float(user_lat), float(user_lon), radius_km)
        return everything, "none"

    def spatial_candidates(self, user_lat: float, user_lon: float, radius_km: float = 15.0) -> tuple[np.ndarray, str]:
        """Rows within `radius_km` of the user ("radius"), or all rows if none is ("radius_fallback")."""
        dist = _haversine_km(user_lat, user_lon, self._lat, self._lon)
        hit = np.flatnonzero(dist <= radius_km)
        return (hit, "radius") if hit.size else (np.arange(len(self.table)), "radius_fallback")

    def filter_matches(self, parsed: ParsedQuery, candidates: np.ndarray) -> tuple[np.ndarray, list[tuple[str, ...]]]:
        """For each candidate: the number of parsed filters it satisfies, and which keys."""
        if not parsed.filters:
            return np.zeros(len(candidates), dtype=np.int64), [()] * len(candidates)
        keys = [[k for k, wanted in parsed.filters.items()
                 if filter_satisfied(k, wanted, self._tags[i], self._opening_hours[i])] for i in candidates]
        return np.array([len(k) for k in keys], dtype=np.int64), [tuple(k) for k in keys]

    def similarity(self, parsed: ParsedQuery, candidates: np.ndarray, mode: Mode = "hybrid",
                   alpha: float = 0.7, raw_query: str | None = None) -> dict[str, np.ndarray]:
        """Scores of the candidates for the residual text: "score" plus its "semantic" / "bm25" parts. Without
        parsed filters, the semantic part encodes the whole `raw_query` (when given) instead of the residual."""
        out: dict[str, np.ndarray] = {}
        if mode in ("semantic", "hybrid"):
            if self.embeddings is None:
                raise ValueError(f"mode {mode!r} needs embeddings; this retriever was created without them")
            sem_text = parsed.residual_clean if parsed.filters or raw_query is None else raw_query
            q = self.encoder.encode_semantic(sem_text)
            emb = self.embeddings if len(candidates) == len(self.table) else self.embeddings[candidates]
            out["semantic"] = emb @ q
        if mode in ("bm25", "hybrid"):
            out["bm25"] = self.bm25.score(parsed.residual_folded, candidates)
        if mode == "semantic":
            out["score"] = out["semantic"]
        elif mode == "bm25":
            out["score"] = out["bm25"]
        else:
            out["score"] = alpha * out["semantic"] + (1 - alpha) * normalize_scores(out["bm25"], self.bm25_norm)
        return out

    # ----------------------------------------------------------------------------------------- search
    def search(self, raw_query: str, *, mode: Mode = "hybrid", top_k: int = 10, alpha: float = 0.7,
               user_lat: float | None = None, user_lon: float | None = None, radius_km: float = 15.0,
               prox_weight: float = 0.05, prox_tau_km: float = 2.0) -> SearchResponse:
        """Search; `user_lat` / `user_lon` (degrees) limit the candidates to `radius_km` around the user when the
        query names no city. When `_wants_distance`, `prox_weight * exp(-dist_km / prox_tau_km)` is added to the
        similarity as a tie-breaker (it never outranks a POI matching more filters)."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; use one of {MODES}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")

        parsed = self.parser.parse(raw_query)
        candidates, city_filter = self.city_candidates(parsed, user_lat, user_lon, radius_km)
        n_matched, matched_keys = self.filter_matches(parsed, candidates)
        scores = self.similarity(parsed, candidates, mode, alpha, raw_query=raw_query)
        sim = scores["score"]
        has_coords = _is_coordinate(user_lat) and _is_coordinate(user_lon)
        dist_km = (_haversine_km(float(user_lat), float(user_lon), self._lat[candidates], self._lon[candidates])
                   if has_coords else None)
        if (dist_km is not None and prox_weight > 0
                and _wants_distance(raw_query, parsed, user_lat if has_coords else None, user_lon)):
            final_score = sim + prox_weight * np.exp(-dist_km / prox_tau_km)
        else:
            final_score = sim

        # np.lexsort sorts by the last key first and is stable: filters desc, then score desc, then table order
        top = np.lexsort((-final_score, -n_matched))[:top_k]
        total = len(parsed.filters)
        hits = []
        for j in top.tolist():
            row = int(candidates[j])
            r = self.table.iloc[row]
            hits.append(SearchHit(
                id=int(self._ids[row]), primary_name=_none_if_missing(r["primary_name"]),
                primary_category=_none_if_missing(r["primary_category"]), city=_none_if_missing(r["city"]),
                matched_filters=int(n_matched[j]), total_filters=total, similarity_score=float(sim[j]),
                lat=float(r["lat"]), lon=float(r["lon"]), merged_ids=self._merged[row],
                matched_filter_keys=matched_keys[j]))

        diagnostics = {
            "city_filter": city_filter,
            "city": parsed.location.canonical_name if parsed.location else None,
            "candidates_with_all_filters": int((n_matched == total).sum()) if total else None,
            "alpha": alpha if mode == "hybrid" else None,
            "radius_km": radius_km if city_filter.startswith("radius") else None,
        }
        return SearchResponse(parsed=parsed, mode=mode, total_candidates=len(candidates), hits=hits,
                              diagnostics=diagnostics)

    def search_many(self, queries: Sequence[str], **kwargs) -> list[SearchResponse]:
        return [self.search(q, **kwargs) for q in queries]
