"""Unit tests of geoir.query.lemmatize (folded lemmas for BM25)."""
import pytest

from geoir.query.lemmatize import domain_lemmas, lemmatize_token, protected_tokens, tokenizer_id
from geoir.query.normalize import tokenize_for_bm25


@pytest.mark.parametrize("forms, lemma", [
    (["kafic", "kafica", "kaficu", "kaficem"], "kafic"),            # domain word, not in the general dictionary
    (["apoteka", "apoteke", "apoteci", "apoteku"], "apoteka"),
    (["pekara", "pekare", "pekari"], "pekara"),                       # the dictionary alone gives pekara -> pekar
    (["dzamija", "dzamiji", "dzamije"], "dzamija"),
    (["cevapi", "cevapa", "cevape"], "cevapi"),
    (["restoran", "restorana", "restoranu"], "restoran"),             # general dictionary
    (["bolnica", "bolnici"], "bolnica"),
])
def test_case_forms_share_a_lemma(forms, lemma):
    assert {lemmatize_token(f) for f in forms} == {lemma}


def test_english_osm_words_and_short_tokens_are_kept():
    assert {"place", "worship", "cafe", "fuel"} <= protected_tokens()
    assert [lemmatize_token(t) for t in ("place", "worship", "cafe", "u", "na", "24/7", "1")] == \
        ["place", "worship", "cafe", "u", "na", "24/7", "1"]


def test_no_lemma_chains():
    assert lemmatize_token("pale") == "paliti"            # one step, not on to "zapaliti"


def test_ambiguous_folded_forms_stay():
    assert lemmatize_token("sala") == "sala"               # sal / salo


def test_diacritics_do_not_matter():
    assert tokenize_for_bm25("kafiću apoteci džamiji ćevape") == tokenize_for_bm25("kaficu apoteci dzamiji cevape") \
        == ["kafic", "apoteka", "dzamija", "cevapi"]


def test_domain_forms_and_tokenizer_id():
    assert domain_lemmas()["benzinske"] == "benzinska" and domain_lemmas()["pumpu"] == "pumpa"
    assert "hbs" in tokenizer_id() and "labels" in tokenizer_id()
