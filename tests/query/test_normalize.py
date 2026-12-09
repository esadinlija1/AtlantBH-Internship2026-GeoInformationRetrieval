import dataclasses

import pytest

from geoir.query.normalize import NormalizedQuery, fold_diacritics, normalize_query, to_cyrillic, to_latin


# --------------------------------------------------------------------------- transliteration
def test_cyrillic_to_latin_with_digraph_letters():
    q = normalize_query("Апотека у Бањој Луци")
    assert q.clean == "apoteka u banjoj luci"
    assert q.folded == "apoteka u banjoj luci"


@pytest.mark.parametrize("cyr, lat", [
    ("љиљан", "ljiljan"), ("Њива", "Njiva"), ("џамија", "džamija"), ("Ђурђевак", "Đurđevak"), ("ћевапи", "ćevapi"),
    ("Јајце", "Jajce"),
])
def test_to_latin_letters(cyr, lat):
    assert to_latin(cyr) == lat


def test_cyrillic_query_keeps_diacritics_in_clean_and_folds_them_in_folded():
    q = normalize_query("Џамија у Ћуприји, Ђурђевак")
    assert q.clean == "džamija u ćupriji đurđevak"
    assert q.folded == "dzamija u cupriji djurdjevak"


def test_to_cyrillic_round_trip():
    for text in ["Banja Luka", "LJUBUŠKI", "Džamija", "Njegoševa", "Đurđevak ćevapi"]:
        assert to_latin(to_cyrillic(text)) == text.replace("LJ", "Lj")   # Љ reads back as title case "Lj"
    assert to_cyrillic("Lj lj LJ dž Nj") == "Љ љ Љ џ Њ"


# --------------------------------------------------------------------------- folding
def test_diacritic_folding_through_pipeline():
    q = normalize_query("Široki Brijeg, Đure Jakšića, Žepče, Čapljina, Ćevapi")
    assert q.folded == "siroki brijeg djure jaksica zepce capljina cevapi"
    assert q.clean == "široki brijeg đure jakšića žepče čapljina ćevapi"


def test_fold_diacritics_function():
    assert fold_diacritics("đak Đurđa  čćšž\tČĆŠŽ") == "djak Djurdja ccsz CCSZ"


def test_decomposed_unicode_is_composed_first():
    q = normalize_query("ćevapi")            # "c" + combining acute accent
    assert q.clean == "ćevapi" and q.folded == "cevapi"


# --------------------------------------------------------------------------- punctuation
def test_numeric_tokens_kept_other_punctuation_removed():
    q = normalize_query('"Apoteka" 24/7?! otvorena 0-24, od 08:00!')
    assert q.clean == "apoteka 24/7 otvorena 0-24 od 08:00"


def test_punctuation_between_letters_becomes_space():
    assert normalize_query("kafić-bar...Sarajevo/Mostar").clean == "kafić bar sarajevo mostar"
    assert normalize_query("„Stari most“ «Mostar»").clean == "stari most mostar"


# --------------------------------------------------------------------------- no intent handling here
def test_normalization_keeps_all_words():
    # intent phrases are removed by geoir.query.intent, not by normalization
    assert normalize_query("Gdje mogu naći pekaru Farina u blizini?").clean == "gdje mogu naći pekaru farina u blizini"
    assert not hasattr(normalize_query("x"), "is_near_intent")


def test_normalization_is_idempotent():
    for text in ["Gdje je Đurđevak, 24/7?", "Најближа апотека", "ćevapi  0-24"]:
        once = normalize_query(text).clean
        assert normalize_query(once).clean == once


# --------------------------------------------------------------------------- edge cases
@pytest.mark.parametrize("text", ["", "   ", "?!"])
def test_empty_input(text):
    q = normalize_query(text)
    assert (q.clean, q.folded) == ("", "")


def test_result_is_frozen_and_keeps_raw():
    raw = "  Gdje je Stari Most?  "
    q = normalize_query(raw)
    assert isinstance(q, NormalizedQuery)
    assert q.raw == raw and q.clean == "gdje je stari most"
    with pytest.raises(dataclasses.FrozenInstanceError):
        q.clean = "x"


def test_folded_is_always_fold_of_clean():
    for text in ["Gdje mogu da nađem ćevabdžinicu?", "Најближа апотека", "Đ", "pekara 24/7"]:
        q = normalize_query(text)
        assert q.folded == fold_diacritics(q.clean)
