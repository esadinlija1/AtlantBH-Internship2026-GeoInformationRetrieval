"""Query encoders and the BM25 index for the three retrieval modes (bm25, semantic, hybrid).

* semantic: `QueryEncoder.encode_semantic` embeds the query text as it is with multilingual-e5-base, exactly like
  `geoir.data.prepare.embed` embeds `nlp_text` (no "query: " / "passage: " prefixes, `use_prefix: false` in the
  manifest). `use_prefix=True` restores the "query: " prefix for older embeddings (pois_v2, pois_v3) built with
  "passage: ". The model is loaded on the first semantic call, so a bm25-only retriever never loads it.
* bm25: `encode_bm25` is `geoir.query.normalize.tokenize_for_bm25`, the tokenizer prepare.py uses for the saved
  index, and `BM25Index` is an in-memory Okapi BM25 over the tokenized `nlp_text`, so "cevapi" finds "ćevapi".

    >>> index = BM25Index(["kafić bašta", "apoteka", "kafić"])
    >>> [round(float(s), 3) for s in index.score("kafic")]
    [0.384, 0.0, 0.53]
"""
from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal, Sequence

import numpy as np

from geoir.query.lemmatize import tokenizer_id
from geoir.query.normalize import tokenize_for_bm25

if TYPE_CHECKING:
    import pandas as pd

Mode = Literal["bm25", "semantic", "hybrid"]
MODES: tuple[Mode, ...] = ("bm25", "semantic", "hybrid")
ScoreNorm = Literal["minmax", "zscore"]

MODEL_NAME = "intfloat/multilingual-e5-base"
QUERY_PREFIX = "query: "          # only with use_prefix=True, for embeddings built with "passage: " (v2, v3)
BM25_FORMAT = 1
BM25_TOKENIZER = tokenizer_id()     # changes with the lemmatizer or the labels file; old indexes are then rebuilt


def encode_bm25(text: str) -> list[str]:
    """The BM25 'encoding' of a query: `tokenize_for_bm25`, the same tokens as the indexed nlp_text."""
    return tokenize_for_bm25(text)


def normalize_scores(scores: np.ndarray, method: ScoreNorm = "minmax") -> np.ndarray:
    """Scale scores into [0, 1], so they can be mixed with cosine similarities.

    minmax: (s - min) / (max - min); zscore: logistic of (s - mean) / std. Constant scores (including a single
    candidate) carry no ranking information and become all zeros.

        >>> normalize_scores(np.array([0.0, 2.0, 4.0])).tolist()
        [0.0, 0.5, 1.0]
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return s.astype(np.float32)
    if method == "minmax":
        span = s.max() - s.min()
        out = (s - s.min()) / span if span > 0 else np.zeros_like(s)
    elif method == "zscore":
        std = s.std()
        out = 1.0 / (1.0 + np.exp(-(s - s.mean()) / std)) if std > 0 else np.zeros_like(s)
    else:
        raise ValueError(f"unknown score normalization {method!r}; use 'minmax' or 'zscore'")
    return out.astype(np.float32)


class BM25Index:
    """Okapi BM25 (k1, b) over a list of documents, with an inverted index for fast scoring.

    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5)), the non-negative variant (Lucene), so a term found in more than
    half of the documents still adds a small positive score instead of a negative one.
    """

    def __init__(self, documents: Iterable[str], *, k1: float = 1.5, b: float = 0.75):
        self._build([tokenize_for_bm25(d) if isinstance(d, str) else [] for d in documents], k1, b)

    @classmethod
    def from_tokens(cls, corpus_tokens: Sequence[Sequence[str]], *, k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        """An index over documents that are already tokenized with `tokenize_for_bm25`."""
        index = cls.__new__(cls)
        index._build([list(d) for d in corpus_tokens], k1, b)
        return index

    def _build(self, docs: list[list[str]], k1: float, b: float) -> None:
        self.k1, self.b = k1, b
        self.corpus_tokens = docs
        self.ids: list[int] | None = None         # POI ids in row order, when the index belongs to a table
        self.n_docs = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs and self.doc_len.sum() > 0 else 1.0

        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(i)
                tfs.append(tf)
        self._postings = {t: (np.array(ids, dtype=np.int64), np.array(tfs, dtype=np.float32))
                          for t, (ids, tfs) in postings.items()}
        self.idf = {t: float(np.log1p((self.n_docs - len(ids) + 0.5) / (len(ids) + 0.5)))
                    for t, (ids, _) in self._postings.items()}
        # document-length part of the denominator, k1 * (1 - b + b * dl / avgdl), computed once
        self._norm = (k1 * (1 - b + b * self.doc_len / self.avgdl)).astype(np.float32)

    @classmethod
    def from_table(cls, table: "pd.DataFrame", column: str = "nlp_text", **kwargs) -> "BM25Index":
        index = cls(table[column].fillna("").tolist(), **kwargs)
        if "id" in table.columns:
            index.ids = [int(i) for i in table["id"]]
        return index

    # ----------------------------------------------------------------------------------------- persistence
    def to_payload(self) -> dict[str, Any]:
        """Plain-Python form of the index: tokens, idf, document lengths and parameters (what gets saved)."""
        return {"format": BM25_FORMAT, "tokenizer": BM25_TOKENIZER, "k1": self.k1, "b": self.b,
                "n_docs": self.n_docs, "avgdl": self.avgdl, "doc_len": self.doc_len.astype(int).tolist(),
                "idf": self.idf, "corpus_tokens": self.corpus_tokens, "ids": self.ids}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "BM25Index":
        if payload.get("format") != BM25_FORMAT:
            raise ValueError(f"unsupported BM25 index format {payload.get('format')!r}")
        if payload.get("tokenizer") != BM25_TOKENIZER:
            raise ValueError(f"BM25 index was tokenized with {payload.get('tokenizer')!r}, expected {BM25_TOKENIZER!r}")
        index = cls.from_tokens(payload["corpus_tokens"], k1=payload["k1"], b=payload["b"])
        index.ids = payload.get("ids")
        return index

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.to_payload(), f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        """Load an index saved by `save` (or by geoir.data.prepare). Only load files you created: pickle can run
        code from an untrusted file."""
        with open(path, "rb") as f:
            return cls.from_payload(pickle.load(f))

    def __len__(self) -> int:
        return self.n_docs

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)

    def score(self, query_folded: str, candidate_indices: np.ndarray | Sequence[int] | None = None) -> np.ndarray:
        """BM25 score of every document (None) or of `candidate_indices`, in that order; float32.

        The query is tokenized like the documents, so clean or folded text both work. A query term repeated n
        times counts n times; terms not in the index add nothing.
        """
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in tokenize_for_bm25(query_folded):
            posting = self._postings.get(term)
            if posting is None:
                continue
            ids, tf = posting
            scores[ids] += self.idf[term] * tf * (self.k1 + 1) / (tf + self._norm[ids])
        if candidate_indices is None:
            return scores
        return scores[np.asarray(candidate_indices, dtype=np.int64)]


class QueryEncoder:
    """Encodes a query for the semantic and bm25 modes; the sentence-transformers model loads lazily.

    `model` can be any object with a sentence-transformers style `encode(list[str], ...)` (handy in tests);
    `model_name` is used only when the model has to be loaded (a hub id or a local folder). `use_prefix` must
    match the embeddings: False for datasets from the current prepare.py, True for v2 / v3 ("passage: ").
    """

    def __init__(self, model_name: str = MODEL_NAME, *, model=None, device: str | None = None,
                 use_prefix: bool = False):
        self.model_name = model_name
        self.device = device
        self.use_prefix = use_prefix
        self._model = model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode_semantic(self, text: str) -> np.ndarray:
        """L2-normalized float32 embedding of the text (with "query: " only if use_prefix), shape (D,)."""
        vec = self.model.encode([QUERY_PREFIX + text if self.use_prefix else text], normalize_embeddings=True, convert_to_numpy=True,
                                show_progress_bar=False)
        vec = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    @staticmethod
    def encode_bm25(text: str) -> list[str]:
        return encode_bm25(text)
