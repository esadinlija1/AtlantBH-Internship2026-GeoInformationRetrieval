"""Rule-based extraction of attribute filters ("sa baštom", "bez pušenja", "24/7", ...) from a query.

    >>> r = extract_filters("Kafić sa baštom i klimom, bez pušenja")
    >>> r.filters, r.clean
    ({'air_conditioning': 'yes', 'outdoor_seating': 'yes', 'smoking': 'no'}, 'kafić')

Keys and values follow data/processed/pois_clean.parquet: `filters` holds OSM tags as a JSON object
(internet_access: wlan/yes/no, outdoor_seating: yes/no, smoking: yes/separated/outside/dedicated/no, ...), and
24/7 lives in the separate `opening_hours` column. Two keys are virtual, because the data spreads them over
several tags; `matches_poi` evaluates them:

* `payment:cards_any` = "yes": any of CARD_PAYMENT_KEYS is "yes";
* `opening_hours` = "24/7": the opening hours are "24/7" or an all-day equivalent ("Mo-Su 00:00-24:00", ...).

Parking is not covered: pois_clean.parquet has no parking tag in `filters` (and a single `parking` POI), so a
parking filter could only ever remove results.

Matching: rule patterns are regexes in folded ASCII form ("\\bklim\\w*"). They run on the folded text, and each
match is mapped back to its character span in `clean`, so diacritics in the query ("baštom", "Đ...") are kept in
the remaining text. Each rule checks its negation patterns before its positive ones, so "bez pušenja" can
never produce smoking=yes. A matched phrase is removed together with a connector right before it ("sa", "s",
"i", "with", "gdje se plaća", "koji ima", ...).
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Mapping, Sequence

from geoir.query.normalize import NormalizedQuery, fold_diacritics, normalize_query

FilterValue = str | tuple[str, ...]

CARDS_ANY = "payment:cards_any"
# every card-payment tag in pois_clean.parquet `filters`
CARD_PAYMENT_KEYS = (
    "payment:credit_cards", "payment:debit_cards", "payment:cards", "payment:card", "payment:visa",
    "payment:visa_electron", "payment:visa_debit", "payment:mastercard", "payment:mastercard_contactless",
    "payment:maestro", "payment:american_express", "payment:diners_club", "payment:diners_club_international",
    "payment:discover_card", "payment:v_pay", "payment:contactless", "payment:girocard", "payment:unionpay",
)
OPEN_24_7 = "24/7"
_ALL_DAY = re.compile(r"^(?:(?:mo-su|mo-su,ph)\s+)?(?:00:00-24:00|00:00-00:00)$", re.IGNORECASE)


@dataclass(frozen=True)
class FilterRule:
    name: str
    positive_patterns: tuple[str, ...]
    filter_key: str
    positive_value: FilterValue
    negation_patterns: tuple[str, ...] = ()
    negated_value: FilterValue | None = None


@dataclass(frozen=True)
class FilterExtractionResult:
    filters: dict[str, str | list[str]]   # tag key -> required value, or a list of accepted values
    clean: str                            # query without the attribute phrases and their connectors
    folded: str                           # fold_diacritics(clean)
    matched_rules: tuple[str, ...]        # rules that fired (a negation without a value still counts)


# --------------------------------------------------------------------------------------------- default rules
# Patterns see normalized, folded text: lowercase ASCII, punctuation turned into spaces except between digits
# ("wi-fi" -> "wi fi", "non-stop" -> "non stop", "24/7" and "0-24" kept).
DEFAULT_FILTER_RULES: tuple[FilterRule, ...] = (
    FilterRule(
        "air_conditioning",
        (r"\bklimatiz\w*", r"\bklim(?:a|e|i|u|om|ama)\b", r"\bair condition\w*", r"\bac\b"),
        "air_conditioning", "yes",
        negation_patterns=(r"\bbez klim\w*", r"\bnema klim\w*", r"\bwithout (?:ac|air condition\w*)"),
        negated_value="no"),
    FilterRule(
        "outdoor_seating",
        (r"\bbast(?:a|e|i|u|om|ama)\b", r"\bteras(?:a|e|i|u|om|ama)\b", r"\bna otvorenom\b", r"\bvani\b",
         r"\boutdoor seating\b", r"\bterrace\b", r"\boutdoor\b"),
        "outdoor_seating", "yes",
        negation_patterns=(r"\bbez bast\w*", r"\bbez teras\w*", r"\bnema bast\w*"),
        negated_value="no"),
    FilterRule(
        "smoking",
        (r"\b(?:za )?pusace\b", r"\bpusack\w*", r"\bdozvoljeno pusenje\b", r"\bpusenje dozvoljeno\b",
         r"\b(?:gdje )?(?:se )?smije (?:se )?pusiti\b", r"\bmoze (?:se )?pusiti\b", r"\bpusenj\w*",
         r"\bsmoking allowed\b", r"\bsmoking\b"),
        "smoking", "yes",
        negation_patterns=(r"\bbez pusenja\b", r"\bzabranjeno pusenje\b", r"\bpusenje zabranjeno\b",
                           r"\bza nepusace\b", r"\bnepusac\w*", r"\bnepusack\w*", r"\bne smije (?:se )?pusiti\b",
                           r"\bnon ?smoking\b", r"\bno smoking\b", r"\bsmoke free\b"),
        negated_value="no"),
    FilterRule(
        "internet_access",
        (r"\b(?:besplatn\w* )?(?:bezicn\w* )?(?:internet\w*|wi ?fi\w*|wlan)\b",
         r"\bfree (?:wi ?fi|internet)\b"),
        "internet_access", ("wlan", "yes"),
        negation_patterns=(r"\bbez (?:interneta|wi ?fi\w*)",),
        negated_value="no"),
    FilterRule(
        "takeaway",
        (r"\b(?:(?:sa )?hran\w* )?za ponijeti\b", r"\bponijeti\b", r"\btake ?away\b", r"\bza van\b",
         r"\bto go\b"),
        "takeaway", ("yes", "only")),
    FilterRule(
        "delivery",
        (r"\bdostav\w*", r"\bdelivery\b", r"\bdelivers?\b"),
        "delivery", "yes",
        negation_patterns=(r"\bbez dostav\w*",),
        negated_value="no"),
    FilterRule(
        "card_payment",
        (r"(?<!sim )\bkartic\w*",r"\bkarticn\w*", r"\bbezgotovinsk\w*", r"\bvisa\b",
         r"\bmaster ?card\b", r"\bmaestro\b", r"\bcard payment\b", r"\b(?:pay|paying) (?:by|with) card\b",
         r"\baccepts? cards?\b", r"\bcards? accepted\b"),
        CARDS_ANY, "yes",
        negation_patterns=(r"\bbez kartic\w*", r"\bsamo gotovin\w*", r"\bcash only\b")),
    FilterRule(
        "wheelchair",
        (r"\b(?:pristup\w* )?(?:za )?invalidsk\w* kolic\w*", r"\bpristup\w* za invalid\w*",
         r"\bprilagod\w* (?:za )?invalid\w*", r"\bpristupac(?:an|n\w*)",r"\bwheelchair\w*(?: accessible)?",
         r"\baccessible\b"),
        "wheelchair", "yes"),
    FilterRule(
        "open_24_7",
        (r"(?<![\w/:-])24/7(?![\w/:-])", r"(?<![\w/:-])0?0-24(?![\w/:-])", r"\bnon ?stop\b",
         r"\bcijel\w* noc\w*", r"\bstalno otvoren\w*", r"\b24 sata\b", r"\b(?:open )?24 hours\b",
         r"\b(?:open )?all night\b"),
        "opening_hours", OPEN_24_7),
    FilterRule(
        "drive_through",
        (r"\bdrive ?(?:through|thru)\b", r"\biz auta\b"),
        "drive_through", "yes"),
    # attributes used by the evaluation set (generate_eval_set.FEATURES)
    FilterRule("lpg", (r"\bautoplin\w*", r"\blpg\b", r"\bplin\w* za aut\w*"), "fuel:lpg", "yes"),
    FilterRule("diesel", (r"\b(?:euro ?)?dizel\w*", r"\b(?:euro ?)?diesel\w*"), "fuel:diesel", "yes"),
    FilterRule("atm", (r"\bbankomatom\b", r"\bwith (?:an )?atm\b"), "atm", "yes"),
    FilterRule("halal", (r"\bhalal\w*",), "diet:halal", ("yes", "only")),
    FilterRule("vegetarian", (r"\bvegetarijan\w*", r"\bvegetarian\b"), "diet:vegetarian", ("yes", "only")),
    FilterRule("vegan", (r"\bvegan\w*",), "diet:vegan", ("yes", "only")),
)

# words that tie an attribute phrase to the query; removed with it when right in front of it (longest first)
CONNECTORS: tuple[str, ...] = tuple(sorted((
    "sa", "s", "i", "with", "and", "koji ima", "koja ima", "koje ima", "koji imaju", "koji nude", "koja nudi", "ima",
    "gdje se placa", "gdje se moze platiti", "gdje mogu platiti", "gdje mogu da platim", "moze se platiti", "placa se",
    "platiti", "placanje", "placanje sa", "pay by", "pay with",
    "koji radi", "koja radi", "koje radi", "rade", "radi", "otvoren", "otvorena", "otvoreno", "gdje", "that has",
    "which has",
), key=len, reverse=True))
_ONE_CONNECTOR = "(?:" + "|".join(re.escape(c) for c in CONNECTORS) + ")"
# a run of connectors goes too: "... i sa klimom", "... i gdje mogu platiti karticom"
_CONNECTOR_RE = re.compile(rf"(?:^|(?<=\s))(?:{_ONE_CONNECTOR}\s+)*{_ONE_CONNECTOR}\s*$")


# --------------------------------------------------------------------------------------------- matching
def _fold_char(ch: str) -> str:
    if ch.isspace():
        return " "
    if ch in "đĐ":
        return "dj" if ch == "đ" else "Dj"
    return unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode("ascii")


def _folded_with_map(text: str) -> tuple[str, list[int]]:
    """Fold `text` character by character, remembering which character of `text` each folded character came from."""
    out, src = [], []
    for i, ch in enumerate(text):
        for c in _fold_char(ch):
            out.append(c)
            src.append(i)
    return "".join(out), src


def _find(text: str, patterns: tuple[re.Pattern, ...]) -> tuple[int, int] | None:
    """First (leftmost, then longest) match of any pattern, as a character span of `text`."""
    folded, src = _folded_with_map(text)
    best = None
    for pat in patterns:
        for m in pat.finditer(folded):
            if m.end() == m.start():
                continue
            span = (src[m.start()], src[m.end() - 1] + 1)
            if best is None or (span[0], -span[1]) < (best[0], -best[1]):
                best = span
            break
    return best


def _cut(text: str, span: tuple[int, int]) -> str:
    """Remove `span` and a connector right before it ("sa", "i", "gdje se plaća", ...)."""
    start, end = span
    before = text[:start]
    folded_before, src = _folded_with_map(before)
    m = _CONNECTOR_RE.search(folded_before)
    if m and m.start() < len(src):
        start = src[m.start()]
    return f"{text[:start]} {text[end:]}"


def _compile(patterns: tuple[str, ...]) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(p) for p in patterns)


def _as_output(value: FilterValue) -> str | list[str]:
    return list(value) if isinstance(value, tuple) else value


def extract_filters(clean_text: str | NormalizedQuery,
                    rules: Sequence[FilterRule] = DEFAULT_FILTER_RULES) -> FilterExtractionResult:
    """Extract attribute filters; `clean_text` is normalized first (a no-op for normalized text).

    Rules run in order. For each rule, every negated phrase is removed first (setting `negated_value` when the
    rule has one); only if none was found are its positive phrases removed. A later rule for the same key
    overwrites an earlier one.
    """
    text = (clean_text if isinstance(clean_text, NormalizedQuery) else normalize_query(clean_text)).clean
    filters: dict[str, str | list[str]] = {}
    fired: list[str] = []
    for rule in rules:
        for patterns, value in ((rule.negation_patterns, rule.negated_value), (rule.positive_patterns, rule.positive_value)):
            compiled, hit = _compile(patterns), False
            while (span := _find(text, compiled)) is not None:
                text, hit = _cut(text, span), True
            if hit:
                if value is not None:
                    filters[rule.filter_key] = _as_output(value)
                fired.append(rule.name)
                break                                         # a negation suppresses the positive patterns
    clean = " ".join(text.split())
    return FilterExtractionResult(filters=filters, clean=clean, folded=fold_diacritics(clean),
                                  matched_rules=tuple(fired))


# --------------------------------------------------------------------------------------------- evaluation
def is_open_24_7(opening_hours: str | None) -> bool:
    if not isinstance(opening_hours, str):
        return False
    oh = " ".join(opening_hours.split())
    return oh == OPEN_24_7 or bool(_ALL_DAY.match(oh))


def poi_tags(poi_filters: Mapping[str, str] | str | None) -> Mapping[str, str]:
    """A POI's `filters` value (JSON string, dict, None or NaN) as a dict."""
    if isinstance(poi_filters, str):
        return json.loads(poi_filters) if poi_filters.strip() else {}
    return poi_filters if isinstance(poi_filters, Mapping) else {}


def _tag_values(value: object) -> set[str]:
    """A POI's tag value as a set of lowercase values: a ';' string is split ("yes;only"), a list (the ENUM_TAGS
    of geoir.data.prepare, e.g. cuisine ["pizza", "italian"]) is taken element by element."""
    if isinstance(value, str):
        return {part.strip().lower() for part in value.split(";")}
    if isinstance(value, (list, tuple, set, frozenset)):
        return {part.strip().lower() for v in value if isinstance(v, str) for part in v.split(";")}
    return set()


def _tag_matches(value: object, accepted: set[str]) -> bool:
    """A tag value matches if any of its values is accepted: bool(set(poi_values) & accepted)."""
    return bool(_tag_values(value) & accepted)


def filter_satisfied(key: str, wanted: str | Sequence[str], tags: Mapping[str, str],
                     opening_hours: str | None = None) -> bool:
    """True if one extracted filter (`key` -> required value or list of accepted values) holds for a POI.

        >>> filter_satisfied("takeaway", ["yes", "only"], {"takeaway": "yes;only"})
        True
        >>> filter_satisfied("cuisine", "pizza", {"cuisine": ["pizza", "italian"]})
        True
        >>> filter_satisfied("payment:cards_any", "yes", {"payment:visa": "yes"})
        True
        >>> filter_satisfied("opening_hours", "24/7", {}, "Mo-Su 00:00-24:00")
        True
    """
    accepted = {wanted.lower()} if isinstance(wanted, str) else {w.lower() for w in wanted}
    if key == "opening_hours":
        return OPEN_24_7 in accepted and is_open_24_7(opening_hours)
    if key == CARDS_ANY:
        return any(_tag_matches(tags.get(k), accepted) for k in CARD_PAYMENT_KEYS)
    return _tag_matches(tags.get(key), accepted)


def count_matched_filters(filters: Mapping[str, str | Sequence[str]], poi_filters: Mapping[str, str] | str | None,
                          opening_hours: str | None = None) -> int:
    """How many of the extracted filters a POI satisfies (0..len(filters))."""
    tags = poi_tags(poi_filters)
    return sum(filter_satisfied(k, w, tags, opening_hours) for k, w in filters.items())


def matches_poi(filters: Mapping[str, str | Sequence[str]], poi_filters: Mapping[str, str] | str | None,
                opening_hours: str | None = None) -> bool:
    """True if a POI satisfies every extracted filter.

    `poi_filters` is the POI's `filters` value (JSON string or dict); a POI without the tag does not match. A
    tag value is compared case-insensitively, element by element when it is a JSON list or a ';' string. The virtual keys
    `payment:cards_any` and `opening_hours` are resolved as described in the module docstring.
    """
    tags = poi_tags(poi_filters)
    return all(filter_satisfied(k, w, tags, opening_hours) for k, w in filters.items())
