"""Deterministic gazetteer: find a city in a query and remove it from the text.

    >>> gaz = CityGazetteer.from_entries([city("Banja Luka", 44.77, 17.19), city("Mostar", 43.34, 17.81)])
    >>> r = gaz.extract("Pekara u Banjoj Luci")
    >>> r.location.canonical_name, r.location.matched_text, r.clean
    ('Banja Luka', 'banjoj luci', 'pekara')

Names are matched in their Bosnian case forms (`generate_case_variants`: "Mostar", "Mostara", "Mostaru",
"Mostarom", ...), with or without diacritics, as whole words, longest phrase first ("Istočno Sarajevo" before
"Sarajevo"). The matched name and a location preposition right before it ("u", "na", "iz", ...) are removed;
an administrative word in between ("u općini Glamoč", "u gradu Mostaru") goes too.

When the query names several cities, the longest match becomes the location, the earliest on ties; the other
names stay in the text.

`clean` may end up empty when the query was only a place ("u Mostaru"); deciding what to search then is left to
the caller (the query parser).

`from_parquet` reads only location columns (never `nlp_text`): `city` and, when present, `settlement` and
`municipality`, with "Grad"/"Općina"/"Opština"/"MZ" prefixes stripped.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Sequence

from geoir.query.normalize import NormalizedQuery, fold_diacritics, normalize_query

CITY_RADIUS_KM = 5.0
NEIGHBOURHOOD_RADIUS_KM = 1.5
# a neighbourhood name whose POIs lie farther apart than this (the same name in several towns: "Mahala",
# "Centar") is not one place and is left out of the gazetteer
NEIGHBOURHOOD_MAX_SPREAD_KM = 3.0
DEFAULT_PARQUET = Path(__file__).resolve().parents[3] / "data" / "processed" / "pois_clean.parquet"

LOCATION_PREPOSITIONS = frozenset({"u", "na", "iz", "oko", "blizu", "kod", "pored", "za", "in", "near", "at"})
# an administrative word right before a place is removed with it: "u općini Glamoč", "u gradu Mostaru"
ADMIN_WORDS = frozenset({
    "opcina", "opcine", "opcini", "opcinu", "opstina", "opstine", "opstini", "opstinu", "grad", "grada", "gradu",
    "naselje", "naselja", "naselju", "mjesto", "mjesta", "mjestu", "municipality", "city", "town",
})
# columns read by from_parquet, in priority order (a name already taken by an earlier column is not added again)
CITY_COLUMNS = ("city", "settlement", "municipality", "neighbourhood")
# search radius and `kind` of the entries of a column; the other columns are cities (CITY_RADIUS_KM)
COLUMN_RADIUS_KM = {"neighbourhood": NEIGHBOURHOOD_RADIUS_KM}
COLUMN_KIND = {"neighbourhood": "neighbourhood"}
ADMIN_PREFIX = re.compile(r"^(?:grad|op[cćč]ina|op[sš]tina|mz|mjesna zajednica|mesna zajednica)\s+", re.IGNORECASE)
# place names that are also everyday words; taking them as locations would eat query words
# ("jezero" = lake, "turbe" = tomb, "bijela" = white, "janje" = lamb, "središte" = centre, ...)
AMBIGUOUS_NAMES = frozenset({
    "jezero", "turbe", "bijela", "mokro", "stijena", "potoci", "brda", "brdo", "dolovi", "dubrave", "gorica", "vida",
    "bok", "trn", "prud", "kamenica", "janja", "becko", "srediste", "dijelovi", "novo selo", "crkvina", "polje",
    "most", "luka", "grad", "selo", "centar",
    # neighbourhood names that are everyday query words ("pizza do 10 km", "velika pijaca", "kafić kraj rijeke")
    "do", "novi", "velika", "kraj", "rudnik", "kula", "carina", "potok", "kanal", "stop", "kamen", "cesma", "ploca",
    "kuka", "slap", "vrela", "srednje", "police", "pivnice", "mesari", "zlatari", "igri", "oaza", "stup", "nasip",
    "gora", "kolo", "uvala", "prolaz", "istok", "jug", "zapad",
})


@dataclass(frozen=True)
class LocationEntry:
    canonical_name: str
    lat: float
    lon: float
    default_radius_km: float
    kind: str = "city"         # "city" or "neighbourhood": the CITY_COLUMNS column the entry comes from


@dataclass(frozen=True)
class ResolvedLocation(LocationEntry):
    matched_text: str = ""     # the surface form as written in the (normalized) query, e.g. "banjoj luci"


@dataclass(frozen=True)
class GazetteerResult:
    location: ResolvedLocation | None
    clean: str                 # query without the location and its preposition; may be empty
    folded: str                # fold_diacritics(clean)


def city(name: str, lat: float, lon: float, radius_km: float = CITY_RADIUS_KM, kind: str = "city") -> LocationEntry:
    return LocationEntry(name, lat, lon, radius_km, kind)


def neighbourhood(name: str, lat: float, lon: float, radius_km: float = NEIGHBOURHOOD_RADIUS_KM) -> LocationEntry:
    return LocationEntry(name, lat, lon, radius_km, "neighbourhood")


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
        self.skipped: tuple[tuple[str, str, str], ...] = ()     # (column, name, reason) left out by from_frame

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
    def from_parquet(cls, parquet_path: Path = DEFAULT_PARQUET, *, min_city_pois: int = 1) -> "CityGazetteer":
        import pandas as pd
        import pyarrow.parquet as pq

        available = set(pq.read_schema(parquet_path).names)
        city_cols = [c for c in CITY_COLUMNS if c in available]
        df = pd.read_parquet(parquet_path, columns=["lat", "lon", *city_cols])   # never nlp_text
        return cls.from_frame(df, min_city_pois=min_city_pois)

    @classmethod
    def from_frame(cls, df, *, min_city_pois: int = 1) -> "CityGazetteer":
        """Places from an in-memory table with `lat`, `lon` and any of CITY_COLUMNS (e.g. a loaded pois_v3).

        Earlier columns win a shared name, so a neighbourhood never shadows a city. Neighbourhoods get
        NEIGHBOURHOOD_RADIUS_KM and kind "neighbourhood"; one whose POIs are more than
        NEIGHBOURHOOD_MAX_SPREAD_KM apart (the 90th percentile distance from their median) is skipped, and the
        skipped names are in `gazetteer.skipped`."""
        city_cols = [c for c in CITY_COLUMNS if c in df.columns]
        df = df[["lat", "lon", *city_cols]].dropna(subset=["lat", "lon"])

        cities: list[LocationEntry] = []
        taken: set[str] = set()
        skipped: list[tuple[str, str, str]] = []
        for col in city_cols:
            spread = NEIGHBOURHOOD_MAX_SPREAD_KM if COLUMN_KIND.get(col) == "neighbourhood" else None
            places, dropped = _group_places(df, col, min_city_pois, max_spread_km=spread)
            skipped += [(col, name, why) for name, why in dropped]
            for key, name, lat, lon in places:
                if key not in taken:
                    taken.add(key)
                    cities.append(city(name, lat, lon, COLUMN_RADIUS_KM.get(col, CITY_RADIUS_KM),
                                       COLUMN_KIND.get(col, "city")))
        gazetteer = cls.from_entries(cities)
        gazetteer.skipped = tuple(skipped)
        return gazetteer

    # ----------------------------------------------------------------------------------------- matching
    def _matches(self, folded_tokens: list[str]) -> list[_Match]:
        found = []
        for i in range(len(folded_tokens)):
            for n in range(1, min(self._max_words, len(folded_tokens) - i) + 1):
                entry = self._index.get(tuple(folded_tokens[i:i + n]))
                if entry is None:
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
        if not matches:
            return GazetteerResult(location=None, clean=clean, folded=fold_diacritics(clean))

        best = min(matches, key=lambda m: (-m.chars, m.start))   # longest match, earliest on ties
        drop = set(range(best.start, best.stop))
        i = best.start - 1
        if i >= 0 and folded[i] in ADMIN_WORDS:
            drop.add(i)
            i -= 1
        if i >= 0 and folded[i] in LOCATION_PREPOSITIONS:
            drop.add(i)
        rest = " ".join(t for i, t in enumerate(tokens) if i not in drop)
        e = best.entry
        location = ResolvedLocation(**{f.name: getattr(e, f.name) for f in fields(LocationEntry)},
                                    matched_text=" ".join(tokens[best.start:best.stop]))
        return GazetteerResult(location=location, clean=rest, folded=fold_diacritics(rest))


# --------------------------------------------------------------------------------------------- parquet helpers
def place_key(name: str) -> str:
    """Grouping key: folded, letters only ("Banjaluka" == "Banja Luka", "Brcko" == "Brčko")."""
    return re.sub(r"[^a-z]", "", _fold(name)) if isinstance(name, str) else ""


_place_key = place_key


def preferred_spelling(counts: "pd.Series") -> str:
    """The display spelling among variants of one place (`counts`: spelling -> number of POIs): one with
    diacritics, then in title case, then the most frequent. geoir.data.prepare uses it for the `city` column, so
    the table and the gazetteer spell every city the same way."""
    return max(counts.index, key=lambda n: (any(ord(c) > 127 for c in n), n[:1].isupper() and not n.isupper(),
                                            counts[n], n))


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


def _spread_km(lat, lon) -> float:
    """90th percentile distance (km, equirectangular) of the points from their median."""
    import numpy as np
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    lat0, lon0 = np.median(lat), np.median(lon)
    d = np.hypot((lat - lat0) * 110.57, (lon - lon0) * 111.32 * np.cos(np.radians(lat0)))
    return float(np.quantile(d, 0.9))


def _group_places(df, col: str, min_pois: int, max_spread_km: float | None = None):
    """For one column: [(key, display name, median lat, median lon)], most POIs first, and the skipped
    [(name, reason)]: ambiguous names (AMBIGUOUS_NAMES) and, with `max_spread_km`, names spread over a larger area."""
    names = df[col].map(clean_place_name)
    keys = names.map(lambda n: _place_key(n) if isinstance(n, str) else None)
    sub = df.assign(place_name=names, place_key=keys).dropna(subset=["place_key"])
    sub = sub[sub["place_key"] != ""]
    out, skipped = [], []
    for key, rows in sub.groupby("place_key", sort=True):
        if len(rows) < min_pois:
            continue
        name = preferred_spelling(rows["place_name"].value_counts())
        if _fold(rows["place_name"].iloc[0]) in AMBIGUOUS_NAMES:
            skipped.append((name, "ambiguous"))
            continue
        if max_spread_km is not None and (spread := _spread_km(rows.lat, rows.lon)) > max_spread_km:
            skipped.append((name, f"spread {spread:.1f} km"))
            continue
        out.append((len(rows), key, name, round(float(rows.lat.median()), 5), round(float(rows.lon.median()), 5)))
    out.sort(key=lambda t: (-t[0], t[1]))
    return [t[1:] for t in out], skipped
