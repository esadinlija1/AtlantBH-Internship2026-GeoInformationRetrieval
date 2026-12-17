"""Unit tests of geoir.retrieval.encoder (BM25 index, score normalization, query encoder with a fake model)."""
import math

import numpy as np
import pandas as pd
import pytest

from geoir.query.normalize import tokenize_for_bm25
from geoir.query.parser import RuleBasedQueryParser
from geoir.query.gazetteer import CityGazetteer
from geoir.retrieval.encoder import QUERY_PREFIX, BM25Index, QueryEncoder, encode_bm25, normalize_scores


class FakeModel:
    """Records what it is asked to encode; returns an unnormalized vector."""

    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return np.array([[3.0, 4.0]], dtype=np.float64)


# --------------------------------------------------------------------------------------------- tokenize
def test_tokenize_folds_case_diacritics_script_and_punctuation_and_lemmatizes():
    assert tokenize_for_bm25("Ćevabdžinica  „ŽELJO“, Бања-Лука 24/7") == ["cevabdzinica", "zelja", "banja", "luka",
                                                                          "24/7"]
    assert encode_bm25("Kafića") == tokenize_for_bm25("kafic") == ["kafic"]


@pytest.mark.parametrize("query", ["Gdje je ĆEVABDŽINICA Željo?", "kafić sa baštom 24/7", "Пицерија у Мостару",
                                   "wi-fi caffe"])
def test_query_and_document_tokens_are_identical(query):
    """The folded and the clean residual give the same tokens, so typing diacritics or not makes no difference."""
    parsed = RuleBasedQueryParser(CityGazetteer.from_entries([])).parse(query)
    assert tokenize_for_bm25(parsed.residual_folded) == tokenize_for_bm25(parsed.residual_clean)
    assert len(tokenize_for_bm25(parsed.residual_folded)) == len(parsed.residual_folded.split())


# --------------------------------------------------------------------------------------------- BM25
@pytest.fixture
def index():
    return BM25Index(["kafić bašta", "apoteka", "kafić", "ćevapi ćevapi roštilj"])


def test_bm25_matches_reference_formula(index):
    n, df, avgdl = 4, 2, (2 + 1 + 1 + 3) / 4
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = [idf * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl)) for dl in (2, 1)]
    scores = index.score("kafic")
    assert scores[[0, 2]] == pytest.approx(expected, rel=1e-5)
    assert scores[1] == scores[3] == 0


def test_bm25_query_without_diacritics_finds_folded_document(index):
    assert index.score("cevapi").argmax() == 3
    assert index.score("ĆEVAPI").tolist() == index.score("cevapi").tolist()


def test_bm25_shorter_document_scores_higher_for_same_tf(index):
    s = index.score("kafic")
    assert s[2] > s[0]


def test_bm25_candidate_indices_keep_requested_order(index):
    full = index.score("kafic apoteka")
    assert index.score("kafic apoteka", np.array([2, 1])).tolist() == [full[2], full[1]]


def test_bm25_unknown_or_empty_query_gives_zeros(index):
    assert not index.score("xyz").any()
    assert not index.score("").any()
    assert index.score("", []).shape == (0,)


def test_bm25_from_table_handles_missing_text():
    idx = BM25Index.from_table(pd.DataFrame({"nlp_text": ["apoteka", None]}))
    assert len(idx) == 2 and idx.score("apoteka")[1] == 0


def test_bm25_save_and_load_round_trip(tmp_path):
    table = pd.DataFrame({"id": [7, 8, 9], "nlp_text": ["kafić bašta", "apoteka", "ćevapi ćevapi"]})
    index = BM25Index.from_table(table)
    index.save(tmp_path / "bm25.pkl")
    loaded = BM25Index.load(tmp_path / "bm25.pkl")
    assert loaded.ids == [7, 8, 9] and loaded.corpus_tokens == [["kafic", "basta"], ["apoteka"], ["cevapi", "cevapi"]]
    assert loaded.idf == index.idf and loaded.avgdl == index.avgdl
    assert loaded.score("ćevapi kafic").tolist() == index.score("ćevapi kafic").tolist()


def test_bm25_load_rejects_other_tokenizer(tmp_path):
    payload = BM25Index(["a"]).to_payload() | {"tokenizer": "str.split"}
    with pytest.raises(ValueError, match="tokenized"):
        BM25Index.from_payload(payload)


def test_bm25_idf_never_negative():
    idx = BM25Index(["kafic"] * 5 + ["apoteka"])
    assert idx.idf["kafic"] > 0


# --------------------------------------------------------------------------------------------- normalize
def test_normalize_minmax_and_constant():
    assert normalize_scores(np.array([1.0, 3.0])).tolist() == [0.0, 1.0]
    assert normalize_scores(np.array([2.0, 2.0])).tolist() == [0.0, 0.0]
    assert normalize_scores(np.array([])).shape == (0,)


def test_normalize_zscore_is_in_unit_interval_and_monotonic():
    out = normalize_scores(np.array([0.0, 1.0, 10.0]), "zscore")
    assert ((out > 0) & (out < 1)).all() and list(out) == sorted(out)


def test_normalize_rejects_unknown_method():
    with pytest.raises(ValueError):
        normalize_scores(np.array([1.0]), "rank")


# --------------------------------------------------------------------------------------------- QueryEncoder
def test_query_encoder_has_no_prefix_by_default_and_normalizes():
    model = FakeModel()
    enc = QueryEncoder(model=model)
    vec = enc.encode_semantic("apoteka")
    assert model.calls[0][0] == ["apoteka"]
    QueryEncoder(model=model, use_prefix=True).encode_semantic("apoteka")
    assert model.calls[1][0] == [QUERY_PREFIX + "apoteka"]
    assert vec.dtype == np.float32 and vec.shape == (2,)
    assert vec.tolist() == pytest.approx([0.6, 0.8])


def test_query_encoder_is_lazy(monkeypatch):
    import sys
    enc = QueryEncoder()
    assert not enc.is_loaded
    assert enc.encode_bm25("Kafić") == ["kafic"]          # bm25 never loads the model
    assert not enc.is_loaded

    loaded = []

    class FakeST(FakeModel):
        def __init__(self, name, device=None):
            super().__init__()
            loaded.append(name)

    fake_module = type(sys)("sentence_transformers")
    fake_module.SentenceTransformer = FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    enc.encode_semantic("a")
    enc.encode_semantic("b")
    assert loaded == ["intfloat/multilingual-e5-base"] and enc.is_loaded
