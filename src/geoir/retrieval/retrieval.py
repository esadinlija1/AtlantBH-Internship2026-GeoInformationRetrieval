"""Geo retrieval over a pois_v* table: parse -> city filter -> attribute filters -> similarity -> cascade ranking.

`GeoRetriever.search` runs, for one query:

1. `RuleBasedQueryParser.parse`: city, attribute filters and the residual text;
2. place filter (`diagnostics["city_filter"]`), by the `kind` of the recognized place: a city keeps the rows
   whose `city` equals it, casefolded ("applied"); a neighbourhood ("Skenderija") the rows whose `neighbourhood`
   has its `place_key` ("neighbourhood_applied"). If no row has it in that column (or the table has no
   `neighbourhood` column), the POIs within the place's `default_radius_km` of its centre ("city_radius" /
   "neighbourhood_radius"); "fallback" to all rows if none is that close. Without a place, if the user's
   coordinates are given, the POIs within `radius_km` of them ("radius"; "radius_fallback" to all rows if none is
   that close). Otherwise all rows ("none");
3. attribute filters: for each candidate, how many of the parsed filters it satisfies (`matched_filters`, scored
   with `geoir.query.filters.filter_satisfied`, the same logic as `matches_poi`);
4. score components (`GeoRetriever.score_components`): cosine of the query embedding (the residual text when the
   parser found filters, otherwise the whole query) and BM25 of the residual, both over the candidates, plus the
   distance to the user when coordinates are given;
5. fusion (`fuse`, plain NumPy): the mode's score, or for hybrid either
   linear: alpha * norm(cosine) + (1 - alpha) * norm(BM25), norms "none" / "minmax" / "zscore" over the candidates,
           plus prox_weight * exp(-dist_km / prox_tau_km) when distance matters (`_wants_distance`), or
   rrf:    sum of 1 / (rrf_k + rank) over the cosine and BM25 rankings of the candidates (a POI with BM25 = 0 gets
           nothing from BM25), plus rrf_dist_weight / (rrf_k + distance rank) when distance matters;
6. ranking: by `matched_filters` descending, then by the fused score descending, then by table order.

The retriever keeps no per-query state, so one instance can serve a notebook, `geoir.eval.evaluate` and an API.
`score_components` + `fuse` let a grid search encode every query once and try many fusion settings on the result.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from geoir.data.artifacts import PROCESSED_DIR, latest_version, paths_for, read_manifest
from geoir.query.filters import filter_satisfied, poi_tags
from geoir.query.gazetteer import CityGazetteer, place_key
from geoir.query.models import ParsedQuery
from geoir.query.parser import RuleBasedQueryParser
from geoir.retrieval.encoder import MODES, BM25Index, Mode, QueryEncoder, ScoreNorm, normalize_scores

# columns a search needs; geometry and the other columns are not loaded from a path
TABLE_COLUMNS = ["id", "primary_name", "primary_category", "city", "lat", "lon", "merged_ids", "filters",
                 "opening_hours", "nlp_text"]
# read from a path when the file has them (older versions do not); the default parser's gazetteer uses them
OPTIONAL_TABLE_COLUMNS = ["neighbourhood"]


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


def _wants_distance(parsed: ParsedQuery, lat, lon) -> bool:
    """True if distance to the user should count: the user's location is known (not None / NaN) and the query
    names no city, or names one but asks for something near (`parsed.is_near_intent`: "u blizini", "najbliži",
    "u krugu od", "near me", ...)."""
    if not (_is_coordinate(lat) and _is_coordinate(lon)):
        return False
    if parsed.location is None:
        return True
    return parsed.is_near_intent


# ------------------------------------------------------------------------------------------------- fusion
Fusion = Literal["linear", "rrf"]
Norm = Literal["none", "minmax", "zscore"]
FUSIONS: tuple[str, ...] = ("linear", "rrf")
NORMS: tuple[str, ...] = ("none", "minmax", "zscore")


def _normalize(scores: np.ndarray, method: str) -> np.ndarray:
    """`normalize_scores` over the candidates, or the scores unchanged for "none"."""
    return scores if method == "none" else normalize_scores(scores, method)


def _ranks(scores: np.ndarray, descending: bool = True) -> np.ndarray:
    """1-based competition ranks ("1224"): tied scores share the best rank, so a tie never depends on row order.

        >>> _ranks(np.array([0.2, 0.9, 0.2, 0.5])).tolist()
        [3, 1, 3, 2]
    """
    key = -np.asarray(scores, dtype=np.float64) if descending else np.asarray(scores, dtype=np.float64)
    return np.searchsorted(np.sort(key), key, side="left") + 1


def _components_mode(components: Mapping[str, Any]) -> Mode:
    has_sem, has_bm25 = components.get("semantic") is not None, components.get("bm25") is not None
    if has_sem and has_bm25:
        return "hybrid"
    if has_sem or has_bm25:
        return "semantic" if has_sem else "bm25"
    raise ValueError("components have neither 'semantic' nor 'bm25' scores")


def fuse(components: Mapping[str, Any], fusion: Fusion = "linear", alpha: float = 0.7, rrf_k: float = 60,
         sem_norm: Norm = "none", bm25_norm: Norm = "minmax", prox_weight: float = 0.05, prox_tau_km: float = 2.0,
         wants_distance: bool = False, rrf_dist_weight: float = 0.5, *, mode: Mode | None = None) -> np.ndarray:
    """Final score of every candidate from `GeoRetriever.score_components` output; plain NumPy, no model.

    `mode` (default: hybrid if both "semantic" and "bm25" are there, else the one that is) picks the lists:

    * linear: semantic / bm25 mode use their raw score; hybrid uses
      alpha * norm(semantic, sem_norm) + (1 - alpha) * norm(bm25, bm25_norm). With `wants_distance` and a
      `dist_km`, prox_weight * exp(-dist_km / prox_tau_km) is added.
    * rrf: sum of 1 / (rrf_k + rank) over the mode's lists, ranks 1-based within the candidates; a candidate with
      BM25 = 0 gets no BM25 term. With `wants_distance` and a `dist_km`, rrf_dist_weight / (rrf_k + distance rank)
      is added (nearest = rank 1). `alpha`, the norms and `prox_*` are not used.

    The defaults give the scores of the original search: hybrid = alpha * cosine + (1 - alpha) * minmax(BM25).

        >>> c = {"semantic": np.array([0.9, 0.8, 0.7]), "bm25": np.array([0.0, 4.0, 2.0]), "dist_km": None}
        >>> fuse(c).round(3).tolist()                       # 0.7 * cos + 0.3 * minmax(bm25)
        [0.63, 0.86, 0.64]
        >>> (fuse(c, "rrf", rrf_k=1) * 12).round(3).tolist()  # 1/(1+r_sem) + 1/(1+r_bm25), no BM25 term for row 0
        [6.0, 10.0, 7.0]
    """
    if fusion not in FUSIONS:
        raise ValueError(f"unknown fusion {fusion!r}; use one of {FUSIONS}")
    for name, norm in (("sem_norm", sem_norm), ("bm25_norm", bm25_norm)):
        if norm not in NORMS:
            raise ValueError(f"unknown {name} {norm!r}; use one of {NORMS}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if rrf_k <= 0:
        raise ValueError(f"rrf_k must be positive, got {rrf_k}")
    # plain floats: a NumPy scalar (np.float64 from a DataFrame row) would turn float32 scores into float64 and
    # break near-ties differently from search(), which gets Python floats
    alpha, rrf_k, prox_weight, prox_tau_km = float(alpha), float(rrf_k), float(prox_weight), float(prox_tau_km)
    rrf_dist_weight = float(rrf_dist_weight)
    mode = mode or _components_mode(components)
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; use one of {MODES}")
    sem = components.get("semantic") if mode in ("semantic", "hybrid") else None
    bm25 = components.get("bm25") if mode in ("bm25", "hybrid") else None
    if (mode != "bm25" and sem is None) or (mode != "semantic" and bm25 is None):
        raise ValueError(f"mode {mode!r} needs the {'semantic and bm25' if mode == 'hybrid' else mode} scores")
    dist = components.get("dist_km")
    use_distance = wants_distance and dist is not None

    if fusion == "linear":
        if mode == "semantic":
            score = sem
        elif mode == "bm25":
            score = bm25
        else:
            score = alpha * _normalize(sem, sem_norm) + (1 - alpha) * _normalize(bm25, bm25_norm)
        if use_distance and prox_weight > 0:
            score = score + prox_weight * np.exp(-np.asarray(dist) / prox_tau_km)
        return score

    n = len(sem) if sem is not None else len(bm25)
    score = np.zeros(n, dtype=np.float64)
    if sem is not None:
        score += 1.0 / (rrf_k + _ranks(sem))
    if bm25 is not None:
        bm25 = np.asarray(bm25)
        score += np.where(bm25 > 0, 1.0 / (rrf_k + _ranks(bm25)), 0.0)
    if use_distance and rrf_dist_weight > 0:
        score += rrf_dist_weight / (rrf_k + _ranks(np.asarray(dist), descending=False))
    return score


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
            import pyarrow.parquet as pq
            names = set(pq.read_schema(table).names)
            table = pd.read_parquet(table, columns=TABLE_COLUMNS + [c for c in OPTIONAL_TABLE_COLUMNS if c in names])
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
        # neighbourhood names are not unified to one spelling in the table: compare by place_key, like the gazetteer
        self._neighbourhood_key = (self.table["neighbourhood"].map(place_key).to_numpy(dtype=object)
                                   if "neighbourhood" in self.table.columns else None)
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
        """Row indices left by the place filter, and what happened: "applied" (rows with the city in `city`),
        "neighbourhood_applied" (rows with the neighbourhood in `neighbourhood`), "city_radius" /
        "neighbourhood_radius" (no row has the place in its column: the POIs within its `default_radius_km`),
        "fallback" (no POI near that place), "radius" / "radius_fallback" (no place, user coordinates given) or
        "none"."""
        everything = np.arange(len(self.table))
        loc = parsed.location
        if loc is not None:
            kind = getattr(loc, "kind", "city")
            if kind == "neighbourhood":
                hit = (np.flatnonzero(self._neighbourhood_key == place_key(loc.canonical_name))
                       if self._neighbourhood_key is not None else np.empty(0, dtype=np.int64))
                if hit.size:
                    return hit, "neighbourhood_applied"
            else:
                hit = np.flatnonzero(self._city_key == loc.canonical_name.casefold())
                if hit.size:
                    return hit, "applied"
            if _is_coordinate(loc.lat) and _is_coordinate(loc.lon) and loc.default_radius_km > 0:
                near, how = self.spatial_candidates(float(loc.lat), float(loc.lon), loc.default_radius_km)
                if how == "radius":
                    return near, f"{kind}_radius"
            return everything, "fallback"
        if _is_coordinate(user_lat) and _is_coordinate(user_lon):
            return self.spatial_candidates(float(user_lat), float(user_lon), radius_km)
        return everything, "none"

    def spatial_candidates(self, user_lat: float, user_lon: float, radius_km: float = 2.0) -> tuple[np.ndarray, str]:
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

    def semantic_scores(self, parsed: ParsedQuery, candidates: np.ndarray, raw_query: str | None = None) -> np.ndarray:
        """Cosine of the query embedding with each candidate's passage embedding. The query text is the residual
        when the parser found filters, otherwise the whole `raw_query` (when given)."""
        if self.embeddings is None:
            raise ValueError("semantic search needs embeddings; this retriever was created without them")
        sem_text = parsed.residual_clean if parsed.filters or raw_query is None else raw_query
        q = self.encoder.encode_semantic(sem_text)
        emb = self.embeddings if len(candidates) == len(self.table) else self.embeddings[candidates]
        return emb @ q

    def bm25_scores(self, parsed: ParsedQuery, candidates: np.ndarray) -> np.ndarray:
        """BM25 of the residual text (`residual_folded`) for each candidate; 0 where no query term occurs."""
        return self.bm25.score(parsed.residual_folded, candidates)

    def score_components(self, parsed: ParsedQuery, candidates: np.ndarray, raw_query: str | None = None,
                         user_lat: float | None = None, user_lon: float | None = None, *,
                         mode: Mode = "hybrid") -> dict[str, Any]:
        """Everything `fuse` and the ranking need for one query, computed once (the query is encoded here):
        "semantic" / "bm25" (None when `mode` does not use them), "dist_km" (None without coordinates),
        "n_matched", "matched_keys"; all aligned with `candidates`."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; use one of {MODES}")
        n_matched, matched_keys = self.filter_matches(parsed, candidates)
        has_coords = _is_coordinate(user_lat) and _is_coordinate(user_lon)
        return {
            "semantic": self.semantic_scores(parsed, candidates, raw_query) if mode != "bm25" else None,
            "bm25": self.bm25_scores(parsed, candidates) if mode != "semantic" else None,
            "dist_km": (_haversine_km(float(user_lat), float(user_lon), self._lat[candidates], self._lon[candidates])
                        if has_coords else None),
            "n_matched": n_matched,
            "matched_keys": matched_keys,
        }

    def similarity(self, parsed: ParsedQuery, candidates: np.ndarray, mode: Mode = "hybrid",
                   alpha: float = 0.7, raw_query: str | None = None) -> dict[str, np.ndarray]:
        """Scores of the candidates without distance: "score" (linear fusion, this retriever's `bm25_norm`) plus
        its "semantic" / "bm25" parts."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; use one of {MODES}")
        out: dict[str, np.ndarray] = {}
        if mode != "bm25":
            out["semantic"] = self.semantic_scores(parsed, candidates, raw_query)
        if mode != "semantic":
            out["bm25"] = self.bm25_scores(parsed, candidates)
        out["score"] = fuse(out, alpha=alpha, bm25_norm=self.bm25_norm, mode=mode)
        return out

    # ----------------------------------------------------------------------------------------- search
    def search(self, raw_query: str, *, mode: Mode = "hybrid", top_k: int = 10, alpha: float = 0.7,
               user_lat: float | None = None, user_lon: float | None = None, radius_km: float = 15.0,
               prox_weight: float = 0.05, prox_tau_km: float = 2.0, fusion: Fusion = "linear", rrf_k: float = 60,
               sem_norm: Norm = "none", bm25_norm: Norm | None = None,
               rrf_dist_weight: float = 0.5) -> SearchResponse:
        """Search; `user_lat` / `user_lon` (degrees) limit the candidates to `radius_km` around the user when the
        query names no city. The fusion parameters go to `fuse` (`bm25_norm=None`: this retriever's
        `bm25_norm`); distance counts only when `_wants_distance`, and never outranks a POI matching more
        filters. `similarity_score` of a hit is the fused score without the distance part."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; use one of {MODES}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")

        parsed = self.parser.parse(raw_query)
        candidates, city_filter = self.city_candidates(parsed, user_lat, user_lon, radius_km)
        comps = self.score_components(parsed, candidates, raw_query, user_lat, user_lon, mode=mode)
        n_matched, matched_keys = comps["n_matched"], comps["matched_keys"]
        wants = _wants_distance(parsed, user_lat, user_lon)
        params = dict(fusion=fusion, alpha=alpha, rrf_k=rrf_k, sem_norm=sem_norm,
                      bm25_norm=self.bm25_norm if bm25_norm is None else bm25_norm, prox_weight=prox_weight,
                      prox_tau_km=prox_tau_km, rrf_dist_weight=rrf_dist_weight, mode=mode)
        sim = fuse(comps, wants_distance=False, **params)
        final_score = fuse(comps, wants_distance=True, **params) if wants else sim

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
            "alpha": alpha if mode == "hybrid" and fusion == "linear" else None,
            "fusion": fusion if mode == "hybrid" else None,
            "uses_distance": bool(wants and comps["dist_km"] is not None),
            "radius_km": (radius_km if city_filter.startswith("radius")
                          else parsed.location.default_radius_km if city_filter.endswith("_radius") else None),
        }
        return SearchResponse(parsed=parsed, mode=mode, total_candidates=len(candidates), hits=hits,
                              diagnostics=diagnostics)

    def search_many(self, queries: Sequence[str], **kwargs) -> list[SearchResponse]:
        return [self.search(q, **kwargs) for q in queries]
