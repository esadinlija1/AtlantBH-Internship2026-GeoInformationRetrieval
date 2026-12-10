"""End-to-end tests of RuleBasedQueryParser.

The queries combine inputs already covered stage by stage in test_normalize.py, test_intent.py, test_gazetteer.py
and test_filters.py: Cyrillic and diacritics, boilerplate and proximity phrases, cities in oblique
cases, and positive / negated attributes. Most tests use the small gazetteer `gaz` (conftest.py); the
`real` tests use the one built from pois_clean.parquet and are skipped without it.
"""
import dataclasses
import json
from pathlib import Path

import pytest

from geoir.query import (CityGazetteer, ParsedQuery, RuleBasedQueryParser, extract_filters, fold_diacritics,
                         normalize_query, strip_intent)
from geoir.query.parser import DANGLING_WORDS, strip_dangling

HANDWRITTEN = Path(__file__).resolve().parents[2] / "data" / "eval" / "handwritten_v1.json"

YES_ONLY = ["yes", "only"]
WIFI = ["wlan", "yes"]


@dataclasses.dataclass
class Case:
    query: str
    residual: str
    location: str | None = None
    filters: dict = dataclasses.field(default_factory=dict)
    near: bool = False
    fallback: bool = False


CASES = {
    # ---- full pipeline: intent + category + filters (with negation) + place in an oblique case
    "full/sarajevo": Case("Gdje mogu da nađem kafić sa baštom i bez pušenja u Sarajevu?", "kafić", "Sarajevo",
                          {"outdoor_seating": "yes", "smoking": "no"}),
    "full/mostar-modifiers": Case("Tražim neki dobar restoran sa terasom i klimom u Mostaru", "restoran",
                                  "Mostar", {"outdoor_seating": "yes", "air_conditioning": "yes"}),
    "full/halal-sarajevo": Case("Zna li neko gdje je halal restoran sa dostavom u Sarajevu?", "restoran", "Sarajevo",
                                {"delivery": "yes", "diet:halal": YES_ONLY}),
    "full/banjaluka-cards": Case("Pokaži mi pekaru za ponijeti gdje se plaća karticom u Banjaluci", "pekaru",
                                 "Banja Luka",
                                 {"takeaway": YES_ONLY, "payment:cards_any": "yes"}),
    "full/siroki-brijeg-fuel": Case("Gdje mogu naći benzinsku pumpu sa autoplinom i dizelom u Širokom Brijegu",
                                    "benzinsku pumpu", "Široki Brijeg",
                                    {"fuel:lpg": "yes", "fuel:diesel": "yes"}),
    "full/istocno-sarajevo": Case("Hotel s pristupom za invalidska kolica i besplatnim wi-fi u Istočnom Sarajevu",
                                  "hotel", "Istočno Sarajevo",
                                  {"wheelchair": "yes", "internet_access": WIFI}),
    "full/admin-word-24-7": Case("apoteka u općini Žepče koja radi non-stop", "apoteka", "Žepče",
                                 {"opening_hours": "24/7"}),
    "full/novi-grad-longest": Case("pekara sa dostavom u Novom Gradu", "pekara", "Novi Grad",
                                   {"delivery": "yes"}),
    # ---- Cyrillic + declension + filter
    "cyr/24-7-banja-luka": Case("Апотека која ради 24/7 у Бањој Луци", "apoteka", "Banja Luka",
                                {"opening_hours": "24/7"}),
    "cyr/basta-tuzla": Case("Кафић са баштом у Тузли", "kafić", "Tuzla", {"outdoor_seating": "yes"}),
    "cyr/nearest-zenica": Case("Најближа пошта у Зеници", "pošta", "Zenica", near=True),
    "cyr/no-smoking-ilidza": Case("Ресторан без пушења на Илиџи", "restoran", "Ilidža", {"smoking": "no"}),
    "cyr/klima-brcko": Case("Покажи ми хотел са климом у Брчком", "hotel", "Brčko",
                            {"air_conditioning": "yes"}),
    # ---- proximity + place + input without diacritics
    "near/ilidza": Case("najblizi bankomat u blizini ilidze", "bankomat", "Ilidža", near=True),
    "near/hadzici": Case("kafic sa bastom blizu mene u hadzicima", "kafic", "Hadžići",
                         {"outdoor_seating": "yes"}, near=True),
    "near/zepce-0-24": Case("apoteka 0-24 u mojoj blizini u zepcu", "apoteka", "Žepče",
                            {"opening_hours": "24/7"}, near=True),
    "near/radius-hadzici": Case("pekara u krugu od 500 metara u Hadžićima", "pekara", "Hadžići", near=True),
    "near/gdje-je-najbliza": Case("gdje je najbliža apoteka u Sarajevu", "apoteka", "Sarajevo",
                                  near=True),
    # ---- cross-lingual (English)
    "en/pharmacy-wifi": Case("Where can I find a pharmacy with wifi in Mostar", "pharmacy", "Mostar",
                             {"internet_access": WIFI}),
    "en/non-smoking-hotels": Case("Show me non-smoking hotels near Sarajevo", "hotels", "Sarajevo",
                                  {"smoking": "no"}),
    "en/vegan-outdoor": Case("looking for a vegan restaurant with outdoor seating in Banja Luka", "restaurant",
                             "Banja Luka", {"diet:vegan": YES_ONLY, "outdoor_seating": "yes"}),
    "en/free-wifi-near-me": Case("cafe with free wifi near me in Zenica", "cafe", "Zenica",
                                 {"internet_access": WIFI}, near=True),
    "en/nearest-atm": Case("nearest atm in Tuzla", "atm", "Tuzla", near=True),
    # ---- normalization details carried through
    "norm/quotes-dj": Case("„Đurđevak“ ćevabdžinica sa baštom, Hadžići!", "đurđevak ćevabdžinica", "Hadžići",
                           {"outdoor_seating": "yes"}),
    "norm/decomposed": Case("ćevapi u Tuzli", "ćevapi", "Tuzla"),
    # ---- conflicts between stages
    "conflict/centar-other-city": Case("kafić sa klimom u centru Tuzle", "kafić u centru", "Tuzla",
                                       {"air_conditioning": "yes"}),
    "conflict/trzni-centar": Case("tržni centar u Mostaru", "tržni centar", "Mostar"),
    "conflict/no-parking-rule": Case("hotel sa parkingom u Mostaru", "hotel sa parkingom", "Mostar"),
    "conflict/sim-card": Case("gdje kupiti sim karticu u Tuzli", "gdje kupiti sim karticu", "Tuzla"),
    # ---- edge cases and fallback
    "edge/city-only": Case("Sarajevo", "sarajevo", "Sarajevo", fallback=True),
    "edge/city-only-oblique": Case("u Mostaru", "u mostaru", "Mostar", fallback=True),
    "edge/place-question": Case("Gdje se nalazi Ilidža?", "ilidža", "Ilidža", fallback=True),
    "edge/intent-only": Case("gdje je", "gdje je", fallback=True),
    "edge/proximity-only": Case("u blizini", "u blizini", near=True, fallback=True),
    "edge/filter-only": Case("sa baštom", "sa baštom", filters={"outdoor_seating": "yes"}, fallback=True),
    "edge/plain": Case("apoteka", "apoteka"),
    "edge/plain-with-number": Case("Pekara Farina 2", "pekara farina 2"),
}


@pytest.fixture(scope="module")
def parser(gaz):
    return RuleBasedQueryParser(gaz)


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_composed_query(parser, case):
    q = parser.parse(case.query)
    assert q.residual_clean == case.residual
    assert q.filters == case.filters
    assert q.is_near_intent is case.near
    assert q.used_fallback is case.fallback
    if case.location is None:
        assert q.location is None
    else:
        assert q.location.canonical_name == case.location


# --------------------------------------------------------------------------- invariants over all composed queries
@pytest.mark.parametrize("query", [c.query for c in CASES.values()], ids=CASES.keys())
def test_invariants(parser, query):
    q = parser.parse(query)
    assert q.residual_clean                                       # never empty for a non-empty query
    assert q.residual_folded == fold_diacritics(q.residual_clean)
    assert (q.clean, q.folded) == (normalize_query(query).clean, normalize_query(query).folded)
    if not q.used_fallback:
        tokens = q.residual_folded.split()
        assert tokens[0] not in DANGLING_WORDS and tokens[-1] not in DANGLING_WORDS
        assert set(tokens) <= set(q.folded.split())               # the residual only removes words


@pytest.mark.parametrize("query", [c.query for c in CASES.values()], ids=CASES.keys())
def test_parser_equals_chaining_the_stages(parser, gaz, query):
    """The parser adds nothing but the residual cleanup and fallback on top of the stages it chains."""
    q = parser.parse(query)
    intent = strip_intent(query)
    only_intent = bool(intent.matched_phrases) and intent.clean == normalize_query(query).clean
    place = gaz.extract("" if only_intent else intent.clean)
    found = extract_filters(place.clean)
    assert q.is_near_intent == intent.is_near_intent and q.intent_phrases == intent.matched_phrases
    assert q.location == place.location
    assert (q.filters, q.matched_rules) == (found.filters, found.matched_rules)
    if not q.used_fallback:
        assert q.residual_clean == strip_dangling(found.clean)


# --------------------------------------------------------------------------- details
def test_full_result(parser):
    q = parser.parse("Gdje mogu da nađem kafić sa baštom i bez pušenja u Sarajevu?")
    assert q.raw == "Gdje mogu da nađem kafić sa baštom i bez pušenja u Sarajevu?"
    assert q.clean == "gdje mogu da nađem kafić sa baštom i bez pušenja u sarajevu"
    assert q.folded == "gdje mogu da nadjem kafic sa bastom i bez pusenja u sarajevu"
    assert q.intent_phrases == ("gdje mogu da nadjem",)
    assert q.location.matched_text == "sarajevu" and q.location.default_radius_km == 5.0
    assert q.matched_rules == ("outdoor_seating", "smoking")
    assert (q.residual_clean, q.residual_folded) == ("kafić", "kafic")


def test_intent_phrases_in_removal_order(parser):
    q = parser.parse("Zna li neko gdje je najbliži neki dobar kafić?")
    assert q.intent_phrases == ("najblizi", "zna li neko gdje je", "neki dobar")
    assert q.residual_clean == "kafić"


@pytest.mark.parametrize("text, stripped", [
    ("i kafić", "kafić"), ("kafić i", "kafić"), ("u na kafić sa", "kafić"), ("the pharmacy", "pharmacy"),
    ("kafić i pivo", "kafić i pivo"), ("i u sa", ""), ("", ""), ("Sa Baštom", "Baštom"),
])
def test_strip_dangling(text, stripped):
    assert strip_dangling(text) == stripped


def test_injected_lexicons_and_options(gaz):
    keep_modifiers = RuleBasedQueryParser(gaz, strip_modifiers=False)
    assert keep_modifiers.parse("neki dobar kafić u Tuzli").residual_clean == "neki dobar kafić"
    no_filters = RuleBasedQueryParser(gaz, filter_rules=())
    q = no_filters.parse("kafić sa baštom u Tuzli")
    assert (q.residual_clean, q.filters) == ("kafić sa baštom", {})
    empty_gaz = RuleBasedQueryParser(CityGazetteer.from_entries([]))
    q = empty_gaz.parse("kafić sa baštom u Tuzli")
    assert (q.residual_clean, q.location) == ("kafić u tuzli", None)


def test_empty_query(parser):
    q = parser.parse("")
    assert (q.residual_clean, q.used_fallback, q.location, q.filters) == ("", False, None, {})


def test_parser_is_callable_and_result_frozen(parser):
    q = parser("apoteka u Tuzli")
    assert isinstance(q, ParsedQuery) and q == parser.parse("apoteka u Tuzli")
    with pytest.raises(dataclasses.FrozenInstanceError):
        q.residual_clean = "x"


# --------------------------------------------------------------------------- real gazetteer
@pytest.fixture(scope="module")
def real_parser(real):
    return RuleBasedQueryParser(real)


@pytest.mark.parametrize("query, residual, location, filters", [
    ("Gdje mogu da nađem kafić sa baštom i bez pušenja u Sarajevu?", "kafić", "Sarajevo",
     {"outdoor_seating": "yes", "smoking": "no"}),
    ("Апотека која ради 24/7 у Бањој Луци", "apoteka", "Banja Luka", {"opening_hours": "24/7"}),
    ("najblizi bankomat u blizini Ilidže", "bankomat", "Ilidža", {}),
    ("Market u Kaknju gdje se plaća karticom", "market", "Kakanj", {"payment:cards_any": "yes"}),
    ("katolicka crkva u Ljubuskom", "katolicka crkva", "Ljubuški", {}),
    ("Pab sa baštom u Vitezu", "pab", "Vitez", {"outdoor_seating": "yes"}),
])
def test_real_parser(real_parser, query, residual, location, filters):
    q = real_parser.parse(query)
    assert (q.residual_clean, q.location.canonical_name, q.filters) == (residual, location, filters)


def test_real_parser_on_handwritten_queries(real_parser):
    if not HANDWRITTEN.exists():
        pytest.skip("data/eval/handwritten_v1.json not available")
    for item in json.loads(HANDWRITTEN.read_text(encoding="utf-8")):
        q = real_parser.parse(item["query"])
        assert q.residual_clean, item["query"]
        assert q.residual_folded == fold_diacritics(q.residual_clean)
