"""Intent classification of a search query: a linear layer over the frozen multilingual-e5 query embedding.

The model is trained offline by `training/train_intent.py` and saved as one joblib artifact (a plain dict, see
`ARTIFACT_FORMAT`): the weights of the linear layer (`coef`, `intercept`) as numpy arrays plus metadata
(`classes`, `embedding_model_name`, `use_query_prefix`, ...). Inference is `softmax(coef @ x + intercept)` in
numpy, so this module needs neither scikit-learn, MLflow nor matplotlib at run time.

Use `predict_from_embedding` in production: the retriever already embeds the query with the same model and the
same convention (`QueryEncoder(use_prefix=False)`, no "query: " prefix, L2-normalized), so the embedding is
computed once. Pass the embedding of the *full* query text: `GeoRetriever.semantic_scores` embeds the residual
when the query has filters, and that vector is not what the classifier was trained on.

    >>> import numpy as np
    >>> clf = IntentClassifier.from_artifact({
    ...     "format": 1, "classes": ["entity", "temporal"], "coef": np.array([[1.0, 0.0], [0.0, 1.0]]),
    ...     "intercept": np.zeros(2), "embedding_model_name": "m", "use_query_prefix": False})
    >>> p = clf.predict_from_embedding(np.array([0.9, 0.1]))
    >>> p.label, round(p.confidence, 3), sorted(p.scores)
    ('entity', 0.708, ['entity', 'temporal'])
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]            # src/geoir/nlu/<file> -> repo root
DEFAULT_ARTIFACT = ROOT / "artifacts" / "intent_clf.joblib"
ARTIFACT_FORMAT = 1
INTENT_CLASSES: tuple[str, ...] = ("entity", "spatial_nearby", "category_location", "descriptive", "temporal")
REQUIRED_KEYS = ("format", "classes", "coef", "intercept", "embedding_model_name", "use_query_prefix")


class Embedder(Protocol):
    """What `predict` needs: `QueryEncoder` from geoir.retrieval.encoder has it."""

    def encode_semantic(self, text: str) -> np.ndarray: ...


@dataclass(frozen=True)
class IntentPrediction:
    label: str                                         # the most probable intent
    confidence: float                                  # its score, in [0, 1]
    scores: dict[str, float] = field(default_factory=dict)   # every class -> score; the scores sum to 1

    def as_tuple(self) -> tuple[str, dict[str, float]]:
        return self.label, self.scores


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class IntentClassifier:
    """Loads the artifact of `training/train_intent.py` and predicts the intent of query embeddings.

    `scores` are the class probabilities for the `logreg` classifier. For `linear_svc` they are a softmax of the
    SVM decision values: they rank the classes the same way, but are not calibrated probabilities
    (`score_type` in the artifact says which one it is)."""

    def __init__(self, path: str | Path = DEFAULT_ARTIFACT):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path}: no intent classifier; train one with "
                                    f"`uv run python training/train_intent.py --data data/intent_synthetic.json`")
        import joblib
        self._init(joblib.load(path), source=str(path))

    @classmethod
    def from_artifact(cls, artifact: Mapping[str, Any]) -> "IntentClassifier":
        """A classifier from an artifact dict that is already in memory (tests, or right after training)."""
        clf = cls.__new__(cls)
        clf._init(artifact, source="<memory>")
        return clf

    def _init(self, artifact: Mapping[str, Any], source: str) -> None:
        if not isinstance(artifact, Mapping):
            raise ValueError(f"{source}: expected a dict artifact, got {type(artifact).__name__}")
        missing = [k for k in REQUIRED_KEYS if k not in artifact]
        if missing:
            raise ValueError(f"{source}: artifact is missing {missing}")
        if artifact["format"] != ARTIFACT_FORMAT:
            raise ValueError(f"{source}: artifact format {artifact['format']!r}, expected {ARTIFACT_FORMAT}")
        self.classes: list[str] = [str(c) for c in artifact["classes"]]
        self.coef = np.asarray(artifact["coef"], dtype=np.float32)
        self.intercept = np.asarray(artifact["intercept"], dtype=np.float32).reshape(-1)
        if self.coef.ndim != 2 or self.coef.shape[0] != len(self.classes) or self.intercept.shape[0] != len(self.classes):
            raise ValueError(f"{source}: coef {self.coef.shape} / intercept {self.intercept.shape} do not match "
                             f"{len(self.classes)} classes")
        self.embedding_model_name: str = artifact["embedding_model_name"]
        self.use_query_prefix: bool = bool(artifact["use_query_prefix"])
        self.score_type: str = artifact.get("score_type", "probability")
        self.metadata: dict[str, Any] = {k: v for k, v in artifact.items() if k not in ("coef", "intercept")}
        self.source = source
        self._embedder: Embedder | None = None

    @property
    def embedding_dim(self) -> int:
        return int(self.coef.shape[1])

    # ----------------------------------------------------------------------------------------- prediction
    def _as_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        x = np.asarray(embeddings, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.embedding_dim:
            raise ValueError(f"embedding shape {np.shape(embeddings)}; the classifier expects dimension "
                             f"{self.embedding_dim} ({self.embedding_model_name})")
        norms = np.linalg.norm(x, axis=1, keepdims=True)  # trained on L2-normalized vectors
        return np.divide(x, norms, out=x.copy(), where=norms > 0)

    def scores_from_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Score matrix, shape (n, n_classes), columns in the order of `classes`."""
        x = self._as_matrix(embeddings)
        return _softmax(x @ self.coef.T + self.intercept)

    def predict_from_embeddings(self, embeddings: np.ndarray) -> list[IntentPrediction]:
        out = []
        for row in self.scores_from_embeddings(embeddings):
            best = int(row.argmax())
            out.append(IntentPrediction(self.classes[best], float(row[best]),
                                        {c: float(s) for c, s in zip(self.classes, row)}))
        return out

    def predict_from_embedding(self, embedding: np.ndarray) -> IntentPrediction:
        """The intent of one query embedding (shape (D,) or (1, D)), e.g. `QueryEncoder.encode_semantic(query)`."""
        if np.ndim(embedding) == 2 and np.shape(embedding)[0] != 1:
            raise ValueError("predict_from_embedding takes one embedding; use predict_from_embeddings for a batch")
        return self.predict_from_embeddings(embedding)[0]

    def predict(self, query: str, embedder: Embedder | None = None) -> IntentPrediction:
        """Embed `query` and classify it; a helper for testing when no embedding exists yet.

        Without `embedder` a `QueryEncoder` with the artifact's model and prefix setting is created (and reused)."""
        if embedder is None:
            if self._embedder is None:
                from geoir.retrieval.encoder import QueryEncoder
                self._embedder = QueryEncoder(self.embedding_model_name, use_prefix=self.use_query_prefix)
            embedder = self._embedder
        else:
            self._check_embedder(embedder)
        return self.predict_from_embedding(embedder.encode_semantic(query))

    def predict_many(self, queries: Sequence[str], embedder: Embedder | None = None) -> list[IntentPrediction]:
        return [self.predict(q, embedder) for q in queries]

    def _check_embedder(self, embedder: Any) -> None:
        """Refuse an encoder whose model or prefix differs from training: its vectors would be meaningless here."""
        prefix = getattr(embedder, "use_prefix", None)
        name = getattr(embedder, "model_name", None)
        if prefix is not None and bool(prefix) != self.use_query_prefix:
            raise ValueError(f"embedder use_prefix={prefix}, but the classifier was trained with "
                             f"use_query_prefix={self.use_query_prefix}")
        if name is not None and name != self.embedding_model_name:   # a warning: it may be a local copy of it
            warnings.warn(f"embedder model {name!r}, but the classifier was trained on {self.embedding_model_name!r}",
                          stacklevel=3)

    def __repr__(self) -> str:
        return (f"IntentClassifier({self.source}, classes={self.classes}, model={self.embedding_model_name!r}, "
                f"use_query_prefix={self.use_query_prefix}, score_type={self.score_type!r})")
