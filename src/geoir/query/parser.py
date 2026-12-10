"""Rule-based query parser: normalization -> intent -> location -> filters -> residual text.

    >>> from geoir.query.gazetteer import city
    >>> parser = RuleBasedQueryParser(CityGazetteer.from_entries([city("Sarajevo", 43.86, 18.41)]))
    >>> q = parser.parse("Gdje mogu da nađem kafić sa baštom i bez pušenja u Sarajevu?")
    >>> q.residual_clean, q.location.canonical_name, q.filters
    ('kafić', 'Sarajevo', {'outdoor_seating': 'yes', 'smoking': 'no'})

Stages (each works on the text the previous one left):
1. `normalize_query`: Cyrillic -> Latin, casefold, punctuation (numeric tokens like 24/7 kept);
2. `strip_intent`: proximity flag, boilerplate ("gdje mogu naći", "where can I find") and filler words removed;
3. `CityGazetteer.extract`: city in any case form, removed with its preposition;
4. `extract_filters`: attributes ("sa baštom", "bez pušenja", "24/7") removed with their connectors.

Then prepositions / conjunctions / articles left dangling at either end are dropped. If nothing remains (the
query was only a place, only boilerplate, only attributes), `residual_clean` falls back to the intent-stripped
text, or to the normalized text when the query was nothing but intent phrases, so the retriever never gets an
empty string. `used_fallback` reports when that happened.
"""
from __future__ import annotations

from typing import Sequence

from geoir.query.filters import DEFAULT_FILTER_RULES, FilterRule, extract_filters
from geoir.query.gazetteer import CityGazetteer
from geoir.query.intent import DEFAULT_INTENT_LEXICON, IntentLexicon, strip_intent
from geoir.query.models import ParsedQuery
from geoir.query.normalize import fold_diacritics, normalize_query

# words that carry no meaning on their own at the edge of the residual text, once the place or attribute they
# belonged to was removed ("kafić i" -> "kafić", "a pharmacy" -> "pharmacy")
DANGLING_WORDS = frozenset({
    "u", "na", "sa", "s", "i", "ili", "kod", "za", "iz", "od", "do", "oko", "blizu", "pored", "a",
    "in", "at", "with", "and", "or", "near", "from", "an", "the",
})


def strip_dangling(text: str, words: frozenset[str] = DANGLING_WORDS) -> str:
    """Drop DANGLING_WORDS from both ends of `text` (compared casefolded and folded); inner words are kept."""
    tokens = text.split()
    while tokens and fold_diacritics(tokens[0].casefold()) in words:
        tokens.pop(0)
    while tokens and fold_diacritics(tokens[-1].casefold()) in words:
        tokens.pop()
    return " ".join(tokens)


class RuleBasedQueryParser:
    """Deterministic query parser; all lexicons and the gazetteer are injected.

    `gazetteer=None` builds the default one from data/processed/pois_clean.parquet (takes about a second), so
    create the parser once and reuse it.
    """

    def __init__(self, gazetteer: CityGazetteer | None = None, *,
                 intent_lexicon: IntentLexicon = DEFAULT_INTENT_LEXICON,
                 filter_rules: Sequence[FilterRule] = DEFAULT_FILTER_RULES,
                 strip_modifiers: bool = True):
        self.gazetteer = gazetteer if gazetteer is not None else CityGazetteer.from_parquet()
        self.intent_lexicon = intent_lexicon
        self.filter_rules = tuple(filter_rules)
        self.strip_modifiers = strip_modifiers

    def __call__(self, raw_query: str) -> ParsedQuery:
        return self.parse(raw_query)

    def parse(self, raw_query: str) -> ParsedQuery:
        normalized = normalize_query(raw_query)

        intent = strip_intent(normalized, self.intent_lexicon, strip_modifiers=self.strip_modifiers)
        # strip_intent returns its input unchanged when the query was nothing but intent phrases
        only_intent = bool(intent.matched_phrases) and intent.clean == normalized.clean
        intent_text = "" if only_intent else intent.clean

        place = self.gazetteer.extract(intent_text)
        found = extract_filters(place.clean, self.filter_rules)

        residual = strip_dangling(found.clean)
        used_fallback = not residual and bool(normalized.clean)
        if used_fallback:
            residual = intent_text or normalized.clean

        return ParsedQuery(
            raw=raw_query, clean=normalized.clean, folded=normalized.folded,
            is_near_intent=intent.is_near_intent, intent_phrases=intent.matched_phrases,
            location=place.location, filters=found.filters, matched_rules=found.matched_rules,
            residual_clean=residual, residual_folded=fold_diacritics(residual), used_fallback=used_fallback,
        )
