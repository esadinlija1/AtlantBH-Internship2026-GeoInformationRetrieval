"""Filter extraction tests. The `pois` tests check the rules against data/processed/pois_clean.parquet and are
skipped when it is missing (data/ is not in git)."""
import dataclasses
import json
from pathlib import Path

import pytest

from geoir.query import normalize_query
from geoir.query.filters import (CARD_PAYMENT_KEYS, CARDS_ANY, DEFAULT_FILTER_RULES, FilterExtractionResult,
                                 FilterRule, extract_filters, is_open_24_7, matches_poi)
from geoir.query.normalize import fold_diacritics

PARQUET = Path(__file__).resolve().parents[2] / "data" / "processed" / "pois_clean.parquet"


# --------------------------------------------------------------------------- single and combined
def test_combined_attributes():
    r = extract_filters("kafić sa baštom i klimom")
    assert r.filters == {"outdoor_seating": "yes", "air_conditioning": "yes"}
    assert r.clean == "kafić"
    assert r.folded == "kafic"
    assert set(r.matched_rules) == {"outdoor_seating", "air_conditioning"}


@pytest.mark.parametrize("query, filters, clean", [
    ("kafić sa klimom", {"air_conditioning": "yes"}, "kafić"),
    ("klimatiziran restoran", {"air_conditioning": "yes"}, "restoran"),
    ("hotel with air conditioning", {"air_conditioning": "yes"}, "hotel"),
    ("restoran sa terasom", {"outdoor_seating": "yes"}, "restoran"),
    ("kafić na otvorenom", {"outdoor_seating": "yes"}, "kafić"),
    ("cafe with outdoor seating", {"outdoor_seating": "yes"}, "cafe"),
    ("kafić sa wi-fi", {"internet_access": ["wlan", "yes"]}, "kafić"),
    ("kafić sa besplatnim internetom", {"internet_access": ["wlan", "yes"]}, "kafić"),
    ("hotel sa bežičnim internetom", {"internet_access": ["wlan", "yes"]}, "hotel"),
    ("restoran sa dostavom", {"delivery": "yes"}, "restoran"),
    ("pizza delivery", {"delivery": "yes"}, "pizza"),
    ("hotel s pristupom za invalidska kolica", {"wheelchair": "yes"}, "hotel"),
    ("muzej pristupačan", {"wheelchair": "yes"}, "muzej"),
    ("McDonalds drive-through", {"drive_through": "yes"}, "mcdonalds"),
    ("brza hrana iz auta", {"drive_through": "yes"}, "brza hrana"),
    ("pumpa sa autoplinom i dizelom", {"fuel:lpg": "yes", "fuel:diesel": "yes"}, "pumpa"),
    ("banka sa bankomatom", {"atm": "yes"}, "banka"),
    ("halal restoran", {"diet:halal": ["yes", "only"]}, "restoran"),
    ("vegan restaurant", {"diet:vegan": ["yes", "only"]}, "restaurant"),
])
def test_single_attributes(query, filters, clean):
    r = extract_filters(query)
    assert r.filters == filters
    assert r.clean == clean


# --------------------------------------------------------------------------- negation
@pytest.mark.parametrize("query, value", [
    ("restoran bez pušenja", "no"), ("kafić za nepušače", "no"), ("nepušački kafić", "no"),
    ("kafić gdje je zabranjeno pušenje", "no"), ("restoran bez pusenja", "no"), ("non-smoking hotel", "no"),
    ("kafić za pušače", "yes"), ("kafić gdje se smije pušiti", "yes"), ("dozvoljeno pušenje", "yes"),
])
def test_smoking(query, value):
    assert extract_filters(query).filters == {"smoking": value}


def test_negation_checked_before_positive():
    r = extract_filters("restoran bez pušenja")
    assert r.filters == {"smoking": "no"} and r.clean == "restoran"
    r = extract_filters("kafić bez bašte, bez klime")
    assert r.filters == {"outdoor_seating": "no", "air_conditioning": "no"}
    assert r.clean == "kafić"


def test_negation_without_value_only_blocks_positive():
    r = extract_filters("pekara bez kartica, samo gotovina")
    assert r.filters == {}
    assert r.clean == "pekara"
    assert r.matched_rules == ("card_payment",)


# --------------------------------------------------------------------------- cards and takeaway
def test_card_payment_and_takeaway():
    r = extract_filters("pekara za ponijeti gdje se plaća karticom")
    assert r.filters == {"takeaway": ["yes", "only"], CARDS_ANY: "yes"}
    assert r.clean == "pekara"


@pytest.mark.parametrize("query", ["prodavnica gdje mogu platiti karticom", "market sa kartičnim plaćanjem",
                                   "restoran visa mastercard", "shop with card payment", "bezgotovinsko plaćanje"])
def test_card_payment_variants(query):
    r = extract_filters(query)
    assert r.filters == {CARDS_ANY: "yes"}
    assert "kartic" not in r.folded and "platiti" not in r.folded


def test_sim_card_is_not_a_payment():
    assert extract_filters("gdje kupiti sim karticu").filters == {}


# --------------------------------------------------------------------------- 24/7
@pytest.mark.parametrize("query", ["apoteka 24/7", "apoteka 0-24", "pumpa 00-24", "apoteka koja radi non-stop",
                                   "nonstop prodavnica", "pekara otvorena cijelu noć", "apoteka stalno otvorena",
                                   "pharmacy open 24 hours"])
def test_open_24_7(query):
    r = extract_filters(query)
    assert r.filters == {"opening_hours": "24/7"}
    assert len(r.clean.split()) == 1


def test_numeric_tokens_not_broken():
    r = extract_filters("restoran 10-22 i apoteka 24/7, 08:00")
    assert r.filters == {"opening_hours": "24/7"}
    assert r.clean == "restoran 10-22 i apoteka 08:00"
    assert extract_filters("broj 124/75 i 10-24").filters == {}       # 24/7 or 0-24 inside other numbers


# --------------------------------------------------------------------------- stripping
def test_no_filters():
    r = extract_filters("apoteka")
    assert r == FilterExtractionResult(filters={}, clean="apoteka", folded="apoteka", matched_rules=())


@pytest.mark.parametrize("query, clean", [
    ("kafić sa baštom i sa bežičnim internetom u Sarajevu", "kafić u sarajevu"),
    ("pumpa u Tuzli sa bežičnim internetom i sa autoplinom", "pumpa u tuzli"),
    ("supermarket sa klimom i gdje mogu platiti karticom u Banjoj Luci", "supermarket u banjoj luci"),
    ("hotel sa bežičnim internetom i koja radi non-stop", "hotel"),
    ("kafić u Banjoj Luci bez pušenja i sa klimom", "kafić u banjoj luci"),
])
def test_no_orphan_conjunction_whatever_the_rule_order(query, clean):
    assert extract_filters(query).clean == clean


def test_connectors_only_removed_next_to_a_phrase():
    r = extract_filters("ćevapi i pivo sa baštom")
    assert r.clean == "ćevapi i pivo"
    assert extract_filters("sarajevo i mostar").clean == "sarajevo i mostar"


def test_patterns_do_not_match_inside_words():
    for q in ["u starom dijelu grada", "baštovan", "klimatolog", "terasasti vinogradi"]:
        assert extract_filters(q).filters == {}, q


def test_diacritics_kept_and_folded_in_sync():
    r = extract_filters("Đurđevak čorba sa baštom i wi-fi")
    assert r.clean == "đurđevak čorba"
    assert r.folded == "djurdjevak corba" == fold_diacritics(r.clean)


def test_accepts_raw_cyrillic_and_normalized_query():
    r = extract_filters("Кафић са баштом")
    assert r.filters == {"outdoor_seating": "yes"} and r.clean == "kafić"
    assert extract_filters(normalize_query("Кафић са баштом")) == r


def test_custom_rules():
    rule = FilterRule("pets", (r"\bpas\b", r"\bpse\w*", r"\bljubim\w*"), "dog", "yes",
                      negation_patterns=(r"\bbez pas\w*", r"\bbez pse\w*"), negated_value="no")
    assert extract_filters("kafić za ljubimce", [rule]).filters == {"dog": "yes"}
    assert extract_filters("hotel bez pasa", [rule]).filters == {"dog": "no"}
    assert extract_filters("kafić sa baštom", [rule]).filters == {}       # default rules not used


def test_result_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        extract_filters("kafić").clean = "x"


def test_eval_set_feature_phrases():
    """Every attribute phrase used by generate_eval_set's descriptive queries maps to that feature's tags."""
    from geoir.evaluation.generate_eval_set import FEATURES
    expected = {"outdoor": "outdoor_seating", "free_wifi": "internet_access", "wifi": "internet_access",
                "wheelchair": "wheelchair", "no_smoking": "smoking", "smoking": "smoking",
                "aircon": "air_conditioning", "takeaway": "takeaway", "cards": CARDS_ANY, "lpg": "fuel:lpg",
                "diesel": "fuel:diesel", "nonstop": "opening_hours", "atm": "atm"}
    assert set(expected) == set(FEATURES)
    for name, (_, phrase) in FEATURES.items():
        r = extract_filters(f"kafić {phrase} u Tuzli")
        assert list(r.filters) == [expected[name]], (name, r.filters)
        assert r.clean == "kafić u tuzli", (name, r.clean)


# --------------------------------------------------------------------------- matches_poi
def test_matches_poi():
    poi = json.dumps({"outdoor_seating": "yes", "internet_access": "wlan", "payment:visa": "yes", "smoking": "no"})
    assert matches_poi({"outdoor_seating": "yes", "internet_access": ["wlan", "yes"], CARDS_ANY: "yes"}, poi)
    assert not matches_poi({"smoking": "yes"}, poi)
    assert not matches_poi({"air_conditioning": "yes"}, poi)          # missing tag -> no match
    assert matches_poi({}, None)
    assert matches_poi({"opening_hours": "24/7"}, None, "Mo-Su 00:00-24:00")
    assert not matches_poi({"opening_hours": "24/7"}, None, "Mo-Su 07:00-23:00")


@pytest.mark.parametrize("oh, ok", [("24/7", True), ("00:00-24:00", True), ("Mo-Su 00:00-24:00", True),
                                    ("Mo-Su,PH 00:00-00:00", True), ("Mo-Su 09:00-24:00", False), (None, False)])
def test_is_open_24_7(oh, ok):
    assert is_open_24_7(oh) is ok


# --------------------------------------------------------------------------- alignment with pois_clean.parquet
@pytest.fixture(scope="module")
def pois():
    if not PARQUET.exists():
        pytest.skip("data/processed/pois_clean.parquet not available")
    import pandas as pd
    df = pd.read_parquet(PARQUET, columns=["filters", "opening_hours"])     # never nlp_text
    return [(json.loads(f) if isinstance(f, str) else {}, oh) for f, oh in zip(df.filters, df.opening_hours)]


def test_rules_use_keys_and_values_present_in_data(pois):
    seen: dict[str, set[str]] = {}
    for tags, _ in pois:
        for k, v in tags.items():
            seen.setdefault(k, set()).add(v)
    assert set(CARD_PAYMENT_KEYS) <= set(seen)
    for rule in DEFAULT_FILTER_RULES:
        if rule.filter_key in (CARDS_ANY, "opening_hours"):
            continue
        assert rule.filter_key in seen, rule.name
        for value in (rule.positive_value, rule.negated_value):
            if value is not None:
                values = {value} if isinstance(value, str) else set(value)
                assert values & seen[rule.filter_key], (rule.name, value, seen[rule.filter_key])


def test_every_rule_matches_real_pois(pois):
    for rule in DEFAULT_FILTER_RULES:
        for value in (rule.positive_value, rule.negated_value):
            if value is None:
                continue
            wanted = {rule.filter_key: value if isinstance(value, str) else list(value)}
            n = sum(matches_poi(wanted, tags, oh) for tags, oh in pois)
            assert n > 0, (rule.name, value)


def test_24_7_matches_more_than_the_literal_value(pois):
    literal = sum(oh == "24/7" for _, oh in pois)
    assert sum(matches_poi({"opening_hours": "24/7"}, tags, oh) for tags, oh in pois) > literal


def test_matches_poi_accepts_list_values():
    from geoir.query.filters import matches_poi
    poi = '{"cuisine": ["pizza", "italian"], "takeaway": "yes;only"}'
    assert matches_poi({"cuisine": "Italian"}, poi)
    assert matches_poi({"cuisine": ["burger", "pizza"], "takeaway": "only"}, poi)
    assert not matches_poi({"cuisine": "burger"}, poi)
