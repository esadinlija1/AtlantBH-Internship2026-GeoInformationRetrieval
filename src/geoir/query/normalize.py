"""Text normalization for queries: Cyrillic -> Latin, casefolding, punctuation cleanup, diacritic folding.

    >>> q = normalize_query("Gdje mogu naći ĆEVABDŽINICU, 24/7?")
    >>> q.clean, q.folded
    ('gdje mogu naći ćevabdžinicu 24/7', 'gdje mogu naci cevabdzinicu 24/7')

Intent handling (proximity detection, boilerplate such as "gdje je") lives in `geoir.query.intent`.

The Serbian/Bosnian alphabet table below is the single source for transliteration in both directions;
`geoir.evaluation.generate_eval_set` uses `to_cyrillic` and `fold_diacritics` from here.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# (Latin, Cyrillic), lowercase, in Latin alphabetical order
ALPHABET = [
    ("a", "а"), ("b", "б"), ("c", "ц"), ("č", "ч"), ("ć", "ћ"), ("d", "д"), ("dž", "џ"), ("đ", "ђ"), ("e", "е"),
    ("f", "ф"), ("g", "г"), ("h", "х"), ("i", "и"), ("j", "ј"), ("k", "к"), ("l", "л"), ("lj", "љ"), ("m", "м"),
    ("n", "н"), ("nj", "њ"), ("o", "о"), ("p", "п"), ("r", "р"), ("s", "с"), ("š", "ш"), ("t", "т"), ("u", "у"),
    ("v", "в"), ("z", "з"), ("ž", "ж"),
]
CYR_TO_LAT = {cyr: lat for lat, cyr in ALPHABET} | {cyr.upper(): lat.capitalize() for lat, cyr in ALPHABET}
LAT_TO_CYR = {lat: cyr for lat, cyr in ALPHABET if len(lat) == 1} | \
             {lat.upper(): cyr.upper() for lat, cyr in ALPHABET if len(lat) == 1}
# digraphs: lowercase, title case and upper case (lj / Lj / LJ); mixed case like "lJ" stays two letters
LAT_DIGRAPHS = {v: cyr if v.islower() else cyr.upper()
                for lat, cyr in ALPHABET if len(lat) == 2 for v in (lat, lat.capitalize(), lat.upper())}
_DIGRAPH_RE = re.compile("|".join(LAT_DIGRAPHS))

# punctuation between two digits is part of a numeric token (24/7, 0-24, 08:00, 1.5); any other non-word
# character (and "_") becomes a space
_PUNCT_RE = re.compile(r"(?<=\d)[/\-:.](?=\d)|([^\w\s]|_)")


@dataclass(frozen=True)
class NormalizedQuery:
    raw: str      # input as given
    clean: str    # casefolded Latin text, punctuation removed (numeric tokens like 24/7 kept), diacritics kept
    folded: str   # ASCII-folded `clean`


def to_latin(text: str) -> str:
    """Serbian/Bosnian Cyrillic -> Latin (љ -> lj, њ -> nj, џ -> dž, ђ -> đ, ћ -> ć); other characters unchanged."""
    return "".join(CYR_TO_LAT.get(ch, ch) for ch in text)


def to_cyrillic(text: str) -> str:
    """Latin -> Serbian/Bosnian Cyrillic: digraphs (lj, nj, dž) first, then single letters."""
    text = _DIGRAPH_RE.sub(lambda m: LAT_DIGRAPHS[m.group(0)], text)
    return "".join(LAT_TO_CYR.get(ch, ch) for ch in text)


def fold_diacritics(text: str) -> str:
    """ASCII-fold: đ -> dj, other diacritics dropped via NFKD (č/ć -> c, š -> s, ž -> z); whitespace collapsed."""
    text = text.replace("đ", "dj").replace("Đ", "Dj")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return " ".join(text.split())


def _clean_punctuation(text: str) -> str:
    return " ".join(_PUNCT_RE.sub(lambda m: " " if m.group(1) else m.group(0), text).split())


def normalize_query(raw_query: str) -> NormalizedQuery:
    """Normalize without removing any words; idempotent (normalizing `clean` again returns it unchanged)."""
    text = unicodedata.normalize("NFC", raw_query)       # compose "c" + U+0301 into "ć" before cleanup
    clean = _clean_punctuation(to_latin(text).casefold())
    return NormalizedQuery(raw=raw_query, clean=clean, folded=fold_diacritics(clean))


def tokenize_for_bm25(text: str) -> list[str]:
    """BM25 tokens of a document or a query: `normalize_query(text).folded.split()`, each token lemmatized with
    `geoir.query.lemmatize.lemmatize_token`.

    The one tokenizer for both sides: `nlp_text` in geoir.data.prepare and the parsed query's residual text.
    Lemmatization works on folded tokens, so "kafića" and "kafica" give the same token.

        >>> tokenize_for_bm25("Apoteci i kafiću, Бања Лука")
        ['apoteka', 'i', 'kafic', 'banja', 'luka']
    """
    from geoir.query.lemmatize import lemmatize_token
    return [lemmatize_token(t) for t in normalize_query(text).folded.split()]
