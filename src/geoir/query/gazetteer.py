"""Deterministic gazetteer: find a city or microlocation in a query and remove it from the text.

    >>> gaz = CityGazetteer.from_entries([city("Banja Luka", 44.77, 17.19), micro("Borik", "Banja Luka", 44.77, 17.20)])
    >>> r = gaz.extract("Pekara na Boriku u Banjoj Luci")
    >>> r.location.canonical_name, r.location.level, r.location.parent_city, r.clean
    ('Borik', 'microlocation', 'Banja Luka', 'pekara')

An administrative word in between ("u općini Glamoč", "u gradu Mostaru") goes too.

Names are matched in their Bosnian case forms (`generate_case_variants`: "Mostar", "Mostara", "Mostaru",
"Mostarom", ...), with or without diacritics, as whole words, longest phrase first ("Istočno Sarajevo" before
"Sarajevo"). The matched name and a location preposition right before it ("u", "na", "iz", ...) are removed.

Which match becomes the location:
* a microlocation wins over a city when the query names no city, or names its parent city
  ("na Skenderiji u Sarajevu" -> Skenderija; both names are removed);
* a microlocation whose parent is not among the named cities is ignored ("u centru Tuzle" -> Tuzla);
* otherwise the longest city match wins, the earliest on ties.

`clean` may end up empty when the query was only a place ("u Mostaru"); deciding what to search then is left to
the caller (the query parser).

`from_parquet` reads only location columns (never `nlp_text`): `city` and, when present, `settlement` and
`municipality` (with "Grad"/"Općina"/"Opština"/"MZ" prefixes stripped) give cities; any suburb / neighbourhood /
quarter column gives microlocations (>= 3 POIs). A curated list of well-known neighbourhoods is always added.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal, Sequence

from geoir.query.normalize import NormalizedQuery, fold_diacritics, normalize_query

CITY_RADIUS_KM = 5.0
MICRO_RADIUS_KM = 1.2
DEFAULT_PARQUET = Path(__file__).resolve().parents[3] / "data" / "processed" / "pois_clean.parquet"

LOCATION_PREPOSITIONS = frozenset({"u", "na", "iz", "oko", "blizu", "kod", "pored", "za", "in", "near", "at"})
# an administrative word right before a place is removed with it: "u općini Glamoč", "u gradu Mostaru"
ADMIN_WORDS = frozenset({
    "opcina", "opcine", "opcini", "opcinu", "opstina", "opstine", "opstini", "opstinu", "grad", "grada", "gradu",
    "naselje", "naselja", "naselju", "mjesto", "mjesta", "mjestu", "municipality", "city", "town",
})
# columns read by from_parquet, in priority order (a name already taken by an earlier column is not added again)
CITY_COLUMNS = ("city", "settlement", "municipality")
MICRO_COLUMNS = ("suburb", "neighbourhood", "neighborhood", "quarter", "city_district", "district",
                 "addr:suburb", "addr:neighbourhood", "addr:quarter")
ADMIN_PREFIX = re.compile(r"^(?:grad|op[cćč]ina|op[sš]tina|mz|mjesna zajednica)\s+", re.IGNORECASE)
# place names that are also everyday words; taking them as locations would eat query words
# ("jezero" = lake, "turbe" = tomb, "bijela" = white, "janje" = lamb, "središte" = centre, ...)
AMBIGUOUS_NAMES = frozenset({
    "jezero", "turbe", "bijela", "mokro", "stijena", "potoci", "brda", "brdo", "dolovi", "dubrave", "gorica", "vida",
    "bok", "trn", "prud", "kamenica", "janja", "becko", "srediste", "dijelovi", "novo selo", "crkvina", "polje",
    "most", "luka", "grad", "selo", "centar",
})
# names that count as a location only right after a location preposition: "u centru" yes, "tržni centar" no
NEEDS_PREPOSITION = frozenset({"centar"})


@dataclass(frozen=True)
class LocationEntry:
    canonical_name: str
    level: Literal["city", "microlocation"]
    parent_city: str
    lat: float
    lon: float
    default_radius_km: float


@dataclass(frozen=True)
class ResolvedLocation(LocationEntry):
    matched_text: str = ""     # the surface form as written in the (normalized) query, e.g. "banjoj luci"


@dataclass(frozen=True)
class GazetteerResult:
    location: ResolvedLocation | None
    clean: str                 # query without the location and its preposition; may be empty
    folded: str                # fold_diacritics(clean)


def city(name: str, lat: float, lon: float, radius_km: float = CITY_RADIUS_KM) -> LocationEntry:
    return LocationEntry(name, "city", name, lat, lon, radius_km)


def micro(name: str, parent_city: str, lat: float, lon: float, radius_km: float = MICRO_RADIUS_KM) -> LocationEntry:
    return LocationEntry(name, "microlocation", parent_city, lat, lon, radius_km)


# Coordinates: median of POIs whose primary_name contains the neighbourhood name (pois_clean.parquet, 3-22 POIs
# each); Centar (Sarajevo) is the Ferhadija / Titova area.
CURATED_MICROLOCATIONS: tuple[LocationEntry, ...] = (
    micro("Baščaršija", "Sarajevo", 43.8600, 18.4313),
    micro("Skenderija", "Sarajevo", 43.8559, 18.4139),
    micro("Grbavica", "Sarajevo", 43.8506, 18.3945),
    micro("Marijin Dvor", "Sarajevo", 43.8563, 18.4086),
    micro("Ilidža", "Sarajevo", 43.8298, 18.3082),
    micro("Dobrinja", "Sarajevo", 43.8291, 18.3462),
    micro("Otoka", "Sarajevo", 43.8482, 18.3665),
    micro("Alipašino Polje", "Sarajevo", 43.8473, 18.3502),
    micro("Mejtaš", "Sarajevo", 43.8615, 18.4204),
    micro("Bistrik", "Sarajevo", 43.8535, 18.4335),
    micro("Koševo", "Sarajevo", 43.8696, 18.4066),
    micro("Pofalići", "Sarajevo", 43.8597, 18.3894),
    micro("Vogošća", "Sarajevo", 43.9004, 18.3443),
    micro("Stup", "Sarajevo", 43.8443, 18.3262),
    micro("Centar", "Sarajevo", 43.8590, 18.4200),
    micro("Borik", "Banja Luka", 44.7715, 17.2044),
    micro("Starčevica", "Banja Luka", 44.7628, 17.2035),
    micro("Obilićevo", "Banja Luka", 44.7644, 17.1926),
    micro("Slatina", "Tuzla", 44.5406, 18.6686),
)


# --------------------------------------------------------------------------------------------- case forms
def _fold(text: str) -> str:
    return normalize_query(text).folded


def _soft(stem: str) -> bool:
    """Stem ends in a palatal (j, lj, nj, č, ć, š, ž, dž, đ, c): such stems take -em / -eg instead of -om / -og."""
    return stem.endswith(("j", "č", "ć", "š", "ž", "đ", "c"))


def _o_e(stem: str, back: str, front: str) -> str:
    return stem + (front if _soft(stem) else back)


def _sibilarize(stem_a: str) -> str:
    """Locative of a feminine -ka/-ga/-ha noun: Gradiška -> Gradišci, Praga -> Prazi, Kruha -> Krusi."""
    for end, repl in (("ka", "ci"), ("ga", "zi"), ("ha", "si")):
        if stem_a.endswith(end):
            return stem_a[:-2] + repl
    return stem_a[:-1] + "i"


def _noun_cases(word: str) -> list[set[str]]:
    """Forms of a head noun per case: [nominative, genitive, dative/locative, accusative, instrumental]."""
    if word.endswith("a"):                                    # feminine: Tuzla, Zenica, Gradiška, Luka
        s = word[:-1]
        return [{word}, {s + "e"}, {s + "i", _sibilarize(word)}, {s + "u"}, {s + "om"}]
    if word.endswith(("o", "e")):                             # neuter: Sarajevo, Jajce, Goražde, Brčko, Pale
        s = word[:-1]
        # -og / -om: adjectival declension of names like Brčko ("u Brčkom"); -ama / -ima: plurals like Pale
        return [{word}, {s + "a", _o_e(s, "og", "eg")}, {s + "u", _o_e(s, "om", "em"), s + "ama"}, {word},
                {_o_e(s, "om", "em"), s + "ima"}]
    if word.endswith("i"):                                    # plural: Hadžići, Laktaši, Pofalići
        s = word[:-1]
        cases = [{word}, {s + "a"}, {s + "ima"}, {s + "e"}, {s + "ima"}]
        if word.endswith(("ski", "ški", "čki", "ćki", "cki")):  # adjectival: Ljubuški -> u Ljubuškom
            for case, extra in zip(cases, ({word}, {s + "og"}, {s + "om"}, {word}, {s + "im"})):
                case |= extra
        return cases
    stems = {word}                                            # masculine: Mostar, Bihać, Travnik, Centar
    m = re.search(r"[^aeiou]a(c|r|k|l|nj|lj)$", word)         # fleeting a: Lukavac -> Lukavca, Kakanj -> Kaknja
    if m:
        stems.add(word[:m.start(1) - 1] + m.group(1))
    return [{word}, {s + "a" for s in stems}, {s + "u" for s in stems}, {word}, {_o_e(s, "om", "em") for s in stems}]


def _modifier_cases(word: str) -> list[set[str]]:
    """Forms of a word in front of the head noun (adjective or noun in apposition), per case."""
    if word.endswith(("i", "o")):                             # Novi, Široki, Gornji / Istočno, Novo, Alipašino
        s = word[:-1]
        return [{word}, {_o_e(s, "og", "eg")}, {_o_e(s, "om", "em")}, {word}, {s + "im"}]
    if word.endswith("a"):                                    # Banja, Kozarska, Velika
        s = word[:-1]
        return [{word}, {s + "e"}, {s + "oj"}, {s + "u"}, {s + "om"}]
    if word.endswith(("in", "ov", "ev")):                     # possessive: Marijin, Popov
        return [{word}, {word + "og", word + "a"}, {word + "om", word + "u"}, {word}, {word + "im"}]
    return [{word}] * 5                                       # Kotor (Varoš), Mrkonjić (Grad): unchanged


def generate_case_variants(name: str) -> set[str]:
    """Folded surface forms of a place name in nominative, genitive, dative/locative, accusative, instrumental.

    Multi-word names inflect every word in agreement ("širokom brijegu"); the leading words may also stay in the
    nominative ("banja luci"), and two-word names are also accepted written together ("banjaluci").
    Hyphenated names add the forms of their first part ("Gornji Vakuf-Uskoplje" -> "gornji vakuf").
    """
    variants: set[str] = set()
    parts = [name] + ([name.split("-")[0]] if "-" in name else [])
    for part in parts:
        words = normalize_query(part).clean.split()          # rules need the diacritics (soft stems, šk -> šc)
        if not words:
            continue
        head = _noun_cases(words[-1])
        mods = [_modifier_cases(w) for w in words[:-1]]
        for case in range(5):                                 # agreement: all words in the same case
            for combo in itertools.product(*(m[case] for m in mods), head[case]):
                variants.add(" ".join(combo))
        head_all = set().union(*head)
        nominative_mods = " ".join(words[:-1])
        for h in head_all:                                    # leading words left in the nominative
            variants.add(f"{nominative_mods} {h}".strip())
            if len(words) == 2:
                variants.add(f"{words[0]}{h}")                # written together: banjaluka, banjaluci
    return {fold_diacritics(v) for v in variants}


# --------------------------------------------------------------------------------------------- gazetteer
@dataclass(frozen=True)
class _Match:
    start: int
    stop: int
    entry: LocationEntry
    chars: int                 # length of the matched surface form; "longest" always means this


class CityGazetteer:
    def __init__(self, index: dict[tuple[str, ...], LocationEntry], entries: tuple[LocationEntry, ...]):
        self._index = index
        self.entries = entries
        self._max_words = max((len(k) for k in index), default=0)
        # all surface forms, longest first (for inspection; matching itself picks longest-first per query)
        self.surface_forms: tuple[str, ...] = tuple(sorted((" ".join(k) for k in index), key=lambda s: (-len(s), s)))

    def __len__(self) -> int:
        return len(self.entries)

    def lookup(self, surface: str) -> LocationEntry | None:
        return self._index.get(tuple(_fold(surface).split()))

    @classmethod
    def from_entries(cls, entries: Sequence[LocationEntry]) -> "CityGazetteer":
        """Index every case form of every entry. When two entries share a form, the nominative form of an entry
        beats an inflected form of another, and otherwise the earlier entry wins."""
        index: dict[tuple[str, ...], LocationEntry] = {}
        entries = tuple(entries)
        for e in entries:                                     # pass 1: base names
            for part in [e.canonical_name] + ([e.canonical_name.split("-")[0]] if "-" in e.canonical_name else []):
                index.setdefault(tuple(_fold(part).split()), e)
        for e in entries:                                     # pass 2: inflected forms
            for form in sorted(generate_case_variants(e.canonical_name)):
                index.setdefault(tuple(form.split()), e)
        return cls(index, entries)

    @classmethod
    def from_parquet(cls, parquet_path: Path = DEFAULT_PARQUET, extra_microlocations: Sequence[LocationEntry] = (),
                     *, min_city_pois: int = 1, min_micro_pois: int = 3,
                     include_curated: bool = True) -> "CityGazetteer":
        import pandas as pd
        import pyarrow.parquet as pq

        available = set(pq.read_schema(parquet_path).names)
        city_cols = [c for c in CITY_COLUMNS if c in available]
        micro_cols = [c for c in MICRO_COLUMNS if c in available]
        df = pd.read_parquet(parquet_path, columns=["lat", "lon", *city_cols, *micro_cols])   # never nlp_text
        df = df.dropna(subset=["lat", "lon"])

        cities: list[LocationEntry] = []
        taken: set[str] = set()
        for col in city_cols:
            groups = _group_places(df, col, min_city_pois)
            for key, name, lat, lon, _ in groups:
                if key not in taken:
                    taken.add(key)
                    cities.append(city(name, lat, lon))

        micros = list(extra_microlocations) + (list(CURATED_MICROLOCATIONS) if include_curated else [])
        micro_taken = {_place_key(m.canonical_name) for m in micros}
        for col in micro_cols:
            for key, name, lat, lon, rows in _group_places(df, col, min_micro_pois):
                if key in micro_taken:
                    continue
                micro_taken.add(key)
                parent = _parent_city(rows, city_cols, cities, lat, lon)
                if parent:
                    micros.append(micro(name, parent, lat, lon))

        # microlocations first: "Ilidža" / "Vogošća" are curated as Sarajevo neighbourhoods
        return cls.from_entries([*micros, *cities])

    # ----------------------------------------------------------------------------------------- matching
    def _matches(self, folded_tokens: list[str]) -> list[_Match]:
        found = []
        for i in range(len(folded_tokens)):
            for n in range(1, min(self._max_words, len(folded_tokens) - i) + 1):
                entry = self._index.get(tuple(folded_tokens[i:i + n]))
                if entry is None:
                    continue
                if _place_key(entry.canonical_name) in NEEDS_PREPOSITION and \
                        (i == 0 or folded_tokens[i - 1] not in LOCATION_PREPOSITIONS):
                    continue
                found.append(_Match(i, i + n, entry, len(" ".join(folded_tokens[i:i + n]))))
        # longest phrase first, then leftmost; keep non-overlapping
        found.sort(key=lambda m: (-m.chars, m.start))
        chosen: list[_Match] = []
        for m in found:
            if all(m.stop <= c.start or m.start >= c.stop for c in chosen):
                chosen.append(m)
        return sorted(chosen, key=lambda m: m.start)

    def extract(self, clean_text: str | NormalizedQuery) -> GazetteerResult:
        """Find the location in a query; `clean_text` is normalized first (a no-op for normalized text)."""
        clean = (clean_text if isinstance(clean_text, NormalizedQuery) else normalize_query(clean_text)).clean
        tokens = clean.split()
        folded = [fold_diacritics(t) for t in tokens]
        matches = self._matches(folded)

        cities = [m for m in matches if m.entry.level == "city"]
        city_names = {m.entry.canonical_name for m in cities}
        micros = [m for m in matches if m.entry.level == "microlocation"
                  and (not cities or m.entry.parent_city in city_names)]
        pick = lambda ms: min(ms, key=lambda m: (-m.chars, m.start))
        if micros:
            best = pick(micros)
            remove = [best] + [m for m in cities if m.entry.canonical_name == best.entry.parent_city]
        elif cities:
            best = pick(cities)
            remove = [best]
        else:
            return GazetteerResult(location=None, clean=clean, folded=fold_diacritics(clean))

        drop: set[int] = set()
        for m in sorted(remove, key=lambda m: m.start):
            drop.update(range(m.start, m.stop))
            i = m.start - 1
            if i >= 0 and folded[i] in ADMIN_WORDS and i not in drop:
                drop.add(i)
                i -= 1
            if i >= 0 and folded[i] in LOCATION_PREPOSITIONS and i not in drop:
                drop.add(i)
        rest = " ".join(t for i, t in enumerate(tokens) if i not in drop)
        e = best.entry
        location = ResolvedLocation(**{f.name: getattr(e, f.name) for f in fields(LocationEntry)},
                                    matched_text=" ".join(tokens[best.start:best.stop]))
        return GazetteerResult(location=location, clean=rest, folded=fold_diacritics(rest))


# --------------------------------------------------------------------------------------------- parquet helpers
def _place_key(name: str) -> str:
    """Grouping key: folded, letters only ("Banjaluka" == "Banja Luka", "Brcko" == "Brčko")."""
    return re.sub(r"[^a-z]", "", _fold(name)) if isinstance(name, str) else ""


def clean_place_name(raw) -> str | None:
    """'Općina Novi Grad' -> 'Novi Grad', 'Grebnice (FBiH)' -> 'Grebnice', 'Gomjenica / Gomjenica' -> 'Gomjenica',
    'MZ "Bistrik"' -> 'Bistrik'; None for postcodes and other non-names."""
    if not isinstance(raw, str):
        return None
    s = re.sub(r"\(.*?\)", " ", raw)
    s = re.split(r"[,/;]", s)[0]
    s = s.replace('"', " ").replace("“", " ").replace("”", " ").replace("„", " ")
    s = " ".join(s.split())
    s = ADMIN_PREFIX.sub("", s).strip()
    if not s or re.search(r"[\d.]", s):
        return None
    return s


def _group_places(df, col: str, min_pois: int):
    """[(key, display name, median lat, median lon, rows)] for one column, most POIs first; ambiguous names skipped."""
    names = df[col].map(clean_place_name)
    keys = names.map(lambda n: _place_key(n) if isinstance(n, str) else None)
    sub = df.assign(place_name=names, place_key=keys).dropna(subset=["place_key"])
    sub = sub[sub["place_key"] != ""]
    out = []
    for key, rows in sub.groupby("place_key", sort=True):
        if len(rows) < min_pois or _fold(rows["place_name"].iloc[0]) in AMBIGUOUS_NAMES:
            continue
        counts = rows["place_name"].value_counts()
        # spelling: prefer one with diacritics and in title case, then the most frequent
        name = max(counts.index, key=lambda n: (any(ord(c) > 127 for c in n), n[:1].isupper() and not n.isupper(),
                                                counts[n], n))
        out.append((key, name, round(float(rows.lat.median()), 5), round(float(rows.lon.median()), 5), rows))
    out.sort(key=lambda t: (-len(t[4]), t[0]))
    return out


def _parent_city(rows, city_cols, cities: list[LocationEntry], lat: float, lon: float) -> str | None:
    for col in city_cols:                                     # most common city of the neighbourhood's POIs
        names = rows[col].map(clean_place_name).dropna()
        if len(names):
            key = _place_key(names.value_counts().index[0])
            for c in cities:
                if _place_key(c.canonical_name) == key:
                    return c.canonical_name
    if not cities:
        return None
    from math import cos, radians
    nearest = min(cities, key=lambda c: (c.lat - lat) ** 2 + ((c.lon - lon) * cos(radians(lat))) ** 2)
    return nearest.canonical_name
