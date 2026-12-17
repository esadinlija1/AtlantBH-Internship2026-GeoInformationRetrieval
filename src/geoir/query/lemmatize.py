"""Lemmatization of folded tokens for BM25, the same for documents (nlp_text) and queries.

Tokens arrive folded ("kafica", "cevape"), because users often type without diacritics, so the lookup tables
are folded too. Three sources, in order of priority:

1. domain words: every word of the category labels file (geoir/resources/category_labels_bs.json) is a fixed
   base form, and its case forms (`generate_case_variants`) map to it: kafica, kaficu -> kafic;
   apoteci -> apoteka; pekare -> pekara (the general dictionary would turn pekara into pekar);
2. protected words: OSM tag keys and values of the labels file (place, worship, cafe, fuel, ...) are English
   and stay as they are (the general dictionary would turn "place" into "platac");
3. simplemma's Serbo-Croatian ("hbs") dictionary, folded; a folded form that belongs to two different lemmas
   (sala -> sal / salo) is ambiguous and stays unchanged. One step only: following a lemma further drifts
   (pale -> paliti -> zapaliti). If the lemma is a domain form, its domain base form is used.

    >>> [lemmatize_token(t) for t in ["kafica", "apoteci", "dzamiji", "restoranu", "place", "24/7", "u"]]
    ['kafic', 'apoteka', 'dzamija', 'restoran', 'place', '24/7', 'u']

The first call loads the dictionary (about 3 seconds); later calls are dictionary lookups.
"""
from __future__ import annotations

import re
from functools import lru_cache

from geoir.query.normalize import fold_diacritics, normalize_query
from geoir.resources import category_label_rules, category_labels_sha256

LANG = "hbs"
MIN_LENGTH = 3          # shorter tokens (u, na, sa, 1) are left alone
_AMBIGUOUS = ""


def _fold(word: str) -> str:
    return fold_diacritics(word.lower())


@lru_cache(maxsize=1)
def protected_tokens() -> frozenset[str]:
    """The English OSM vocabulary of the labels file: tag keys and values split into words."""
    words = set()
    for rule in category_label_rules():
        for key, value in rule.conditions:
            words.update(re.split(r"[_:\s-]+", f"{key} {value}".lower()))
    return frozenset(w for w in words if w)


@lru_cache(maxsize=1)
def domain_lemmas() -> dict[str, str]:
    """Folded case form -> folded base form, for every word of the category labels."""
    from geoir.query.gazetteer import generate_case_variants

    bases = sorted({_fold(w) for rule in category_label_rules() for label in rule.labels
                    for w in normalize_query(label).clean.split() if len(w) >= MIN_LENGTH})
    out = {b: b for b in bases}
    for base in bases:
        for form in sorted(generate_case_variants(base)):
            if " " not in form:
                out.setdefault(form, base)
    return out


@lru_cache(maxsize=1)
def dictionary_lemmas() -> dict[str, str]:
    """Folded form -> folded lemma from simplemma's hbs dictionary; ambiguous forms and identities dropped."""
    from simplemma.strategies.dictionaries.dictionary_factory import DefaultDictionaryFactory

    found: dict[str, str] = {}
    for form, lemma in DefaultDictionaryFactory().get_dictionary(LANG).items():
        f, l = _fold(form), _fold(lemma)
        if not (f.isascii() and l.isascii() and f.isalpha() and l.isalpha()):
            continue                                  # Cyrillic entries, multi-word or odd forms
        prev = found.get(f)
        if prev is None:
            found[f] = l
        elif prev != l:
            found[f] = _AMBIGUOUS
    return {f: l for f, l in found.items() if l and l != f}


def lemmatize_token(token: str) -> str:
    """Lemma of one folded, lowercase token (see the module docstring for the rules)."""
    if len(token) < MIN_LENGTH or not token.isalpha():
        return token
    domain = domain_lemmas()
    if token in domain:
        return domain[token]
    if token in protected_tokens():
        return token
    lemma = dictionary_lemmas().get(token)
    if lemma is None:
        return token
    return domain.get(lemma, lemma)


def tokenizer_id() -> str:
    """Identifies the tokenization: saved BM25 indexes from another tokenizer are not reused."""
    import simplemma
    return (f"normalize_query(text).folded.split() + lemmatize_token "
            f"(simplemma {getattr(simplemma, '__version__', '?')} {LANG}, labels {category_labels_sha256()[:12]})")
