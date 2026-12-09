"""Intent stripping: detect proximity intent and remove conversational boilerplate from a query.

    >>> r = strip_intent("Gdje mogu da nađem neki dobar kafić u blizini?")
    >>> r.clean, r.folded, r.is_near_intent, r.matched_phrases
    ('kafić', 'kafic', True, ('u blizini', 'gdje mogu da nadjem', 'neki dobar'))

The phrase lists are injected through an `IntentLexicon` (DEFAULT_INTENT_LEXICON covers Bosnian and English).
Phrases are stored folded (ASCII, "đ" as "dj") and compiled into diacritic-tolerant patterns, so
"gdje mogu da nadjem" matches "gdje mogu da nađem" as well as the text typed without diacritics. Matching is
done on `clean` (diacritics kept) and `folded` is recomputed from the result, so the two never drift apart even
though "đ" -> "dj" changes the length of the text.

Order: proximity phrases, then boilerplate, then (optionally) filler modifiers; within each group the longest
phrase is tried first, so "gdje mogu da nadjem" is removed before "gdje mogu" can match part of it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from geoir.query.normalize import NormalizedQuery, fold_diacritics, normalize_query


@dataclass(frozen=True)
class IntentLexicon:
    proximity_phrases: tuple[str, ...]
    boilerplate_phrases: tuple[str, ...]
    filler_modifiers: tuple[str, ...] = ()


@dataclass(frozen=True)
class IntentResult:
    clean: str                         # input `clean` without intent phrases (falls back to the input if emptied)
    folded: str                        # fold_diacritics(clean)
    is_near_intent: bool               # a proximity phrase matched
    matched_phrases: tuple[str, ...]   # canonical (folded) lexicon phrases, in order of removal


DEFAULT_INTENT_LEXICON = IntentLexicon(
    proximity_phrases=(
        "u mojoj blizini", "u neposrednoj blizini", "u blizini mene", "u blizini", "blizu mene", "oko mene",
        "pored mene", "nedaleko od mene", "u krugu od", "najblizi", "najbliza", "najblize", "najblizih", "najblizem",
        "najblizoj", "near me", "nearby", "closest", "nearest",
    ),
    boilerplate_phrases=(
        "gdje mogu da nadjem", "gdje mogu pronaci", "gdje mogu naci", "gdje se tacno nalazi", "gdje se nalazi",
        "gdje se nalaze", "gdje se moze naci", "gdje se moze", "gdje ima da se kupi", "gdje ima dobar",
        "gdje ima dobra", "gdje ima dobro", "gdje da nadjem", "gdje da kupim", "gdje da pojedem", "gdje da popijem",
        "gdje da popravim", "gdje da napunim", "mozes li mi reci gdje je", "mozes li mi pokazati",
        "mozete li mi reci", "zna li neko gdje je", "zna li ko gdje je", "kako da dodjem do", "kako doci do",
        "uputstvo do", "put do", "gdje mogu", "gdje imaju", "gdje ima", "gdje su", "gdje je", "pokazi mi",
        "prikazi mi", "pronadji mi", "nadji mi", "daj mi", "treba mi", "trebaju mi", "trazim", "zanima me",
        "interesuje me", "htio bih", "htjela bih", "zelim", "preporuka za", "preporucite", "koji ima", "koja ima",
        "koje ima", "koji imaju", "koji nude", "koja nudi", "lokacija za", "lokacija", "adresa za", "adresa",
        "where can i find", "where is the", "where is", "where are", "looking for", "find me", "show me", "i need",
    ),
    filler_modifiers=(
        "neki dobar", "neka dobra", "neko dobro", "neki", "neka", "neko", "dobar", "dobra", "dobro", "najbolji",
        "najbolja", "najbolje", "poznati", "poznata", "poznato",
    ),
)

# folded letter -> pattern for every spelling it can have in `clean`
_LETTER = {"c": "[cčć]", "s": "[sš]", "z": "[zž]"}
# a proximity phrase ending in "od" ("u krugu od") usually carries a distance; it is removed with the phrase
_DISTANCE = r"(?:\s+\d+(?:[.,]\d+)?(?:\s*(?:km|m|metara|metra|kilometar|kilometra|kilometara))?(?!\w))?"
_GAP = "\x00"   # marks a removed span: later phrases may not match across it


def canonical(phrase: str) -> str:
    """Lexicon form of a phrase: casefolded, ASCII-folded, single-spaced."""
    return fold_diacritics(phrase.casefold())


def phrase_pattern(phrase: str) -> str:
    """Regex for a folded phrase: diacritic-tolerant (c -> [cčć], s -> [sš], z -> [zž], dj -> đ|dj), whole words."""
    parts, words = [], canonical(phrase).split()
    for word in words:
        out, i = [], 0
        while i < len(word):
            if word.startswith("dj", i):
                out.append("(?:đ|dj)")
                i += 2
            else:
                out.append(_LETTER.get(word[i], re.escape(word[i])))
                i += 1
        parts.append("".join(out))
    tail = _DISTANCE if words and words[-1] == "od" else ""
    return r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)" + tail


@lru_cache(maxsize=32)
def _compile(phrases: tuple[str, ...]) -> tuple[tuple[str, re.Pattern], ...]:
    canon = list(dict.fromkeys(c for c in map(canonical, phrases) if c))     # dedupe, keep order
    return tuple((c, re.compile(phrase_pattern(c), re.IGNORECASE)) for c in sorted(canon, key=len, reverse=True))


def _remove(text: str, phrases: tuple[str, ...], matched: list[str]) -> tuple[str, bool]:
    hit = False
    for canon, pattern in _compile(phrases):
        text, n = pattern.subn(_GAP, text)
        if n:
            matched.extend([canon] * n)
            hit = True
    return text, hit


def strip_intent(clean_text: str | NormalizedQuery, lexicon: IntentLexicon = DEFAULT_INTENT_LEXICON, *,
                 strip_modifiers: bool = True) -> IntentResult:
    """Remove intent phrases from a query.

    `clean_text` is a NormalizedQuery or a string; a string is passed through `normalize_query` first (a no-op
    for text that is already normalized), so raw input like "Gdje je Stari most?" works too. If nothing would
    be left, the normalized input is returned unchanged, with the detected intent and matches still reported.
    """
    base = (clean_text if isinstance(clean_text, NormalizedQuery) else normalize_query(clean_text)).clean
    matched: list[str] = []
    text, near = _remove(base, lexicon.proximity_phrases, matched)
    text, _ = _remove(text, lexicon.boilerplate_phrases, matched)
    if strip_modifiers:
        text, _ = _remove(text, lexicon.filler_modifiers, matched)
    clean = " ".join(text.replace(_GAP, " ").split()) or base
    return IntentResult(clean=clean, folded=fold_diacritics(clean), is_near_intent=near,
                        matched_phrases=tuple(matched))
