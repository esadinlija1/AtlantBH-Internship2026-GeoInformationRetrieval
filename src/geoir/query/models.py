"""Data model of a parsed query (output of `geoir.query.parser.RuleBasedQueryParser`)."""
from __future__ import annotations

from dataclasses import dataclass

from geoir.query.gazetteer import ResolvedLocation


@dataclass(frozen=True)
class ParsedQuery:
    raw: str                              # input as given
    clean: str                            # normalized: Latin, casefolded, punctuation removed, diacritics kept
    folded: str                           # fold_diacritics(clean)
    is_near_intent: bool                  # "u blizini", "najbliži", "near me", ...
    intent_phrases: tuple[str, ...]       # canonical intent / boilerplate / modifier phrases removed, in order
    location: ResolvedLocation | None     # city named in the query
    filters: dict[str, str | list[str]]   # attribute predicates (see geoir.query.filters.matches_poi)
    matched_rules: tuple[str, ...]        # filter rules that fired
    residual_clean: str                   # what is left for the retriever; never empty for a non-empty query
    residual_folded: str                  # fold_diacritics(residual_clean)
    used_fallback: bool                   # True if nothing was left and residual_clean is a fallback text
