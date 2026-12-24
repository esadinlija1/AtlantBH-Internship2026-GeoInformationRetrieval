"""IntentClassifier.predict_from_embedding: output format, on a small artifact (no model download, no training)."""
import math

import joblib
import numpy as np
import pytest

from geoir.nlu import INTENT_CLASSES, IntentClassifier, IntentPrediction

DIM = 8


@pytest.fixture
def artifact():
    rng = np.random.default_rng(0)
    return {"format": 1, "classes": list(INTENT_CLASSES), "coef": rng.normal(size=(len(INTENT_CLASSES), DIM)),
            "intercept": rng.normal(size=len(INTENT_CLASSES)), "embedding_model_name": "intfloat/multilingual-e5-base",
            "use_query_prefix": False, "classifier": "logreg", "score_type": "probability"}


@pytest.fixture
def clf(artifact, tmp_path):
    path = tmp_path / "intent_clf.joblib"
    joblib.dump(artifact, path)
    return IntentClassifier(path)


def test_predict_from_embedding_format(clf):
    p = clf.predict_from_embedding(np.ones(DIM, dtype=np.float32))
    assert isinstance(p, IntentPrediction)
    assert isinstance(p.label, str) and p.label in INTENT_CLASSES
    assert set(p.scores) == set(INTENT_CLASSES)
    assert all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in p.scores.values())
    assert math.isclose(sum(p.scores.values()), 1.0, rel_tol=1e-5)
    assert p.label == max(p.scores, key=p.scores.get)
    assert p.confidence == p.scores[p.label]
    assert p.as_tuple() == (p.label, p.scores)


def test_predict_from_embedding_accepts_row_vector_and_rejects_wrong_dim(clf):
    v = np.linspace(-1, 1, DIM)
    assert clf.predict_from_embedding(v[None, :]) == clf.predict_from_embedding(v)
    with pytest.raises(ValueError, match="dimension"):
        clf.predict_from_embedding(np.ones(DIM + 1))


def test_predict_uses_the_given_embedder(clf):
    class Embedder:
        use_prefix = False

        def encode_semantic(self, text):
            return np.full(DIM, float(len(text)))

    assert clf.predict("kafić u Mostaru", Embedder()) == clf.predict_from_embedding(np.ones(DIM))
    Embedder.use_prefix = True
    with pytest.raises(ValueError, match="use_prefix"):
        clf.predict("kafić u Mostaru", Embedder())


def test_missing_artifact_and_bad_artifact(artifact, tmp_path):
    with pytest.raises(FileNotFoundError):
        IntentClassifier(tmp_path / "nope.joblib")
    with pytest.raises(ValueError, match="missing"):
        IntentClassifier.from_artifact({k: v for k, v in artifact.items() if k != "coef"})
