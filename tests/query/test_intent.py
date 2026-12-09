import dataclasses

import pytest

from geoir.query import normalize_query
from geoir.query.intent import DEFAULT_INTENT_LEXICON, IntentLexicon, IntentResult, phrase_pattern, strip_intent
from geoir.query.normalize import fold_diacritics


# --------------------------------------------------------------------------- longest-first, diacritics
def test_longest_multiword_phrase_with_diacritics():
    r = strip_intent("Gdje mogu da nađem pekaru u Sarajevu?")
    assert r.clean == "pekaru u sarajevu"
    assert r.folded == "pekaru u sarajevu"
    assert r.matched_phrases == ("gdje mogu da nadjem",)       # not "gdje mogu" + leftover "da nađem"


def test_longest_first_within_boilerplate():
    assert strip_intent("Gdje mogu naći pekaru Farina?").matched_phrases == ("gdje mogu naci",)
    assert strip_intent("where is the old bridge").clean == "old bridge"
    assert strip_intent("zna li neko gdje je Vrelo Bosne").clean == "vrelo bosne"


@pytest.mark.parametrize("text", ["gdje mogu naći pekaru", "gdje mogu naci pekaru", "GDJE MOGU NAĆI pekaru"])
def test_with_and_without_diacritics(text):
    r = strip_intent(text)
    assert (r.clean, r.folded) == ("pekaru", "pekaru")


def test_dj_length_shift_keeps_clean_and_folded_in_sync():
    # "đ" (1 char) folds to "dj" (2 chars): a phrase removed after a đ-word must not shift the folded text
    for text in ["Đurđevak gdje mogu naći", "Đurđevak gdje mogu naci", "gdje mogu da nađem Đurđevak đak",
                 "pronađi mi Đuričin dućan"]:
        r = strip_intent(text)
        assert r.folded == fold_diacritics(r.clean)
    assert strip_intent("Đurđevak gdje mogu naći").clean == "đurđevak"
    assert strip_intent("Đurđevak gdje mogu naći").folded == "djurdjevak"
    assert strip_intent("pronađi mi Đuričin dućan").clean == "đuričin dućan"


def test_dj_matches_both_spellings():
    assert strip_intent("kako da dođem do Baščaršije").clean == "baščaršije"
    assert strip_intent("kako da dodjem do Bascarsije").clean == "bascarsije"


def test_phrases_do_not_match_inside_words():
    # "adresar" contains "adresa", "trazimo" contains "trazim", "jezero" starts with "je"
    r = strip_intent("adresar trazimo gdje jezero", strip_modifiers=False)
    assert r.clean == "adresar trazimo gdje jezero"
    assert r.matched_phrases == ()


def test_phrases_removed_anywhere_and_repeatedly():
    r = strip_intent("tražim restoran, treba mi parking, tražim")
    assert r.clean == "restoran parking"
    assert r.matched_phrases == ("treba mi", "trazim", "trazim")


def test_removed_span_does_not_join_its_neighbours():
    # removing "najbliži" must not turn "gdje ... je" into the phrase "gdje je"
    assert strip_intent("gdje najbliži je bankomat").clean == "gdje je bankomat"


# --------------------------------------------------------------------------- proximity
def test_proximity_flag():
    r = strip_intent("Najbliža apoteka u blizini")
    assert r.is_near_intent is True
    assert r.clean == "apoteka"
    assert set(r.matched_phrases) == {"najbliza", "u blizini"}


@pytest.mark.parametrize("text, clean", [
    ("kafić u mojoj blizini", "kafić"),
    ("bankomat u neposrednoj blizini", "bankomat"),
    ("pekara u blizini mene", "pekara"),
    ("bankomat blizu mene", "bankomat"),
    ("Најближа пошта", "pošta"),                   # Cyrillic input
    ("apoteka u krugu od 2 km", "apoteka"),       # the distance goes with "u krugu od"
    ("pekara u krugu od 1.5 km", "pekara"),
    ("pekara u krugu od 500 metara", "pekara"),
    ("pharmacy near me", "pharmacy"),
    ("nearest atm", "atm"),
])
def test_proximity_variants(text, clean):
    r = strip_intent(text)
    assert r.is_near_intent is True
    assert r.clean == clean


def test_no_proximity_without_phrase():
    r = strip_intent("hotel u Mostaru")
    assert r.is_near_intent is False
    assert r.clean == "hotel u mostaru"


def test_proximity_matched_before_boilerplate():
    r = strip_intent("gdje je najbliži bankomat")
    assert r.matched_phrases == ("najblizi", "gdje je")
    assert r.clean == "bankomat"


# --------------------------------------------------------------------------- English
def test_english_intent_removed():
    r = strip_intent("Where can I find a pharmacy in Mostar")
    assert r.clean in ("a pharmacy in mostar", "pharmacy in mostar")
    assert r.matched_phrases == ("where can i find",)


def test_english_show_me_and_looking_for():
    assert strip_intent("Show me museums in Sarajevo").clean == "museums in sarajevo"
    assert strip_intent("looking for hostels nearby").clean == "hostels"


# --------------------------------------------------------------------------- filler modifiers
def test_strip_modifiers_toggle():
    assert strip_intent("neki dobar kafić").clean == "kafić"
    assert strip_intent("neki dobar kafić", strip_modifiers=True).matched_phrases == ("neki dobar",)
    r = strip_intent("neki dobar kafić", strip_modifiers=False)
    assert r.clean == "neki dobar kafić"
    assert r.matched_phrases == ()


def test_modifiers_after_boilerplate():
    r = strip_intent("gdje ima dobra pizzeria najbolja u gradu")
    assert r.clean == "pizzeria u gradu"
    assert r.matched_phrases == ("gdje ima dobra", "najbolja")


# --------------------------------------------------------------------------- injection & fallback
def test_custom_lexicon():
    lex = IntentLexicon(proximity_phrases=("tu negdje",), boilerplate_phrases=("molim te", "Gdje Ćemo"))
    r = strip_intent("molim te gdje ćemo jesti ćevape tu negdje, gdje je", lex)
    assert r.is_near_intent is True
    assert r.clean == "jesti ćevape gdje je"           # "gdje je" is not in this lexicon
    assert r.matched_phrases == ("tu negdje", "gdje cemo", "molim te")   # stored folded
    assert strip_intent("pekara u blizini", lex).is_near_intent is False


def test_empty_lexicon_is_a_no_op():
    r = strip_intent("Gdje je najbliža pekara?", IntentLexicon((), ()))
    assert (r.clean, r.is_near_intent, r.matched_phrases) == ("gdje je najbliža pekara", False, ())


@pytest.mark.parametrize("text", ["gdje je", "Gdje je?", "daj mi adresa", "neki dobar"])
def test_empty_result_falls_back_to_input(text):
    r = strip_intent(text)
    assert r.clean != ""
    assert r.clean == normalize_query(text).clean
    assert r.matched_phrases                              # what matched is still reported


def test_fallback_keeps_near_intent():
    r = strip_intent("u blizini")
    assert (r.clean, r.is_near_intent, r.matched_phrases) == ("u blizini", True, ("u blizini",))


@pytest.mark.parametrize("text", ["", "  ", "?!"])
def test_empty_input(text):
    assert strip_intent(text) == IntentResult(clean="", folded="", is_near_intent=False, matched_phrases=())


# --------------------------------------------------------------------------- API details
def test_accepts_normalized_query():
    q = normalize_query("Покажи ми музеј у Сарајеву")
    assert strip_intent(q) == strip_intent(q.clean) == strip_intent(q.raw)
    assert strip_intent(q).clean == "muzej u sarajevu"


def test_result_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        strip_intent("gdje je pekara").clean = "x"


def test_default_lexicon_is_stored_folded():
    for group in dataclasses.astuple(DEFAULT_INTENT_LEXICON):
        for phrase in group:
            assert phrase == fold_diacritics(phrase.casefold())


def test_phrase_pattern_is_diacritic_tolerant():
    import re
    pat = re.compile(phrase_pattern("gdje mogu da nadjem"))
    assert pat.fullmatch("gdje mogu da nađem") and pat.fullmatch("gdje mogu da nadjem")
    assert not pat.search("gdje mogu da nadjemo")
