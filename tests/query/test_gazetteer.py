"""Gazetteer tests.

Most tests use a small hand-made gazetteer (no data needed). The `real` tests load data/processed/pois_clean.parquet
and are skipped when it is missing (data/ is not in git).
"""
import dataclasses

import pytest

from geoir.query import normalize_query
from geoir.query.gazetteer import (CURATED_MICROLOCATIONS, DEFAULT_PARQUET, CityGazetteer, GazetteerResult,
                                   LocationEntry, ResolvedLocation, city, clean_place_name, generate_case_variants,
                                   micro)
from geoir.query.normalize import fold_diacritics

ENTRIES = [
    *CURATED_MICROLOCATIONS,
    city("Sarajevo", 43.8563, 18.4131), city("Istočno Sarajevo", 43.8203, 18.3540), city("Mostar", 43.3438, 17.8078),
    city("Banja Luka", 44.7722, 17.1910), city("Široki Brijeg", 43.3830, 17.5940), city("Gradiška", 45.1450, 17.2540),
    city("Goražde", 43.6680, 18.9760), city("Tuzla", 44.5384, 18.6763), city("Zenica", 44.2034, 17.9077),
    city("Hadžići", 43.8230, 18.2020), city("Žepče", 44.4260, 18.0380), city("Novi Grad", 45.0490, 16.3780),
    city("Grad", 44.0000, 17.0000), city("Brijeg", 43.5000, 17.5000), city("Bihać", 44.8169, 15.8708),
    city("Lukavac", 44.5420, 18.5260), city("Brčko", 44.8726, 18.8098), city("Pale", 43.8170, 18.5690),
]


@pytest.fixture(scope="module")
def gaz():
    return CityGazetteer.from_entries(ENTRIES)


@pytest.fixture(scope="module")
def real():
    if not DEFAULT_PARQUET.exists():
        pytest.skip("data/processed/pois_clean.parquet not available")
    return CityGazetteer.from_parquet()


# --------------------------------------------------------------------------- case forms
@pytest.mark.parametrize("name, forms", [
    ("Široki Brijeg", {"siroki brijeg", "sirokog brijega", "sirokom brijegu", "sirokim brijegom"}),
    ("Banja Luka", {"banja luka", "banje luke", "banjoj luci", "banja luci", "banjaluci", "banjaluka", "banju luku"}),
    ("Novi Grad", {"novi grad", "novog grada", "novom gradu", "novim gradom"}),
    ("Istočno Sarajevo", {"istocno sarajevo", "istocnog sarajeva", "istocnom sarajevu"}),
    ("Stari Grad", {"stari grad", "starog grada", "starom gradu"}),
    ("Alipašino Polje", {"alipasino polje", "alipasinog polja", "alipasinom polju"}),
    ("Tuzla", {"tuzla", "tuzle", "tuzli", "tuzlu", "tuzlom"}),
    ("Gradiška", {"gradiska", "gradiske", "gradisci", "gradisku", "gradiskom"}),
    ("Foča", {"foca", "foce", "foci", "focu", "focom"}),
    ("Skenderija", {"skenderija", "skenderije", "skenderiji", "skenderiju"}),
    ("Sarajevo", {"sarajevo", "sarajeva", "sarajevu", "sarajevom"}),
    ("Jajce", {"jajce", "jajca", "jajcu", "jajcem"}),
    ("Goražde", {"gorazde", "gorazda", "gorazdu"}),
    ("Brčko", {"brcko", "brcka", "brcku", "brckom"}),
    ("Mostar", {"mostar", "mostara", "mostaru", "mostarom"}),
    ("Bihać", {"bihac", "bihaca", "bihacu", "bihacem"}),
    ("Travnik", {"travnik", "travnika", "travniku", "travnikom"}),
    ("Lukavac", {"lukavac", "lukavca", "lukavcu", "lukavcem"}),        # fleeting a
    ("Kakanj", {"kakanj", "kaknja", "kaknju", "kaknjem"}),
    ("Ljubuški", {"ljubuski", "ljubuskog", "ljubuskom"}),               # adjectival declension
    ("Centar", {"centar", "centra", "centru", "centrom"}),
    ("Hadžići", {"hadzici", "hadzica", "hadzicima"}),
    ("Pale", {"pale", "pala", "palama"}),
    ("Marijin Dvor", {"marijin dvor", "marijinog dvora", "marijinom dvoru", "marijin dvoru"}),
])
def test_case_variants(name, forms):
    variants = generate_case_variants(name)
    assert forms <= variants, forms - variants
    assert all(v == fold_diacritics(v) for v in variants)        # all folded ASCII


def test_case_variants_use_soft_endings_only_after_palatals():
    assert "sirokeg brijega" not in generate_case_variants("Široki Brijeg")
    assert "mostarem" not in generate_case_variants("Mostar")
    assert {"gornjeg vakufa", "gornjem vakufu"} <= generate_case_variants("Gornji Vakuf-Uskoplje")


# --------------------------------------------------------------------------- grammatical cases in queries
@pytest.mark.parametrize("query, name, matched", [
    ("restoran u Mostaru", "Mostar", "mostaru"),
    ("autobus iz Sarajeva", "Sarajevo", "sarajeva"),
    ("hotel u Banjoj Luci", "Banja Luka", "banjoj luci"),
    ("hotel u Banja Luci", "Banja Luka", "banja luci"),
    ("hotel u Banjaluci", "Banja Luka", "banjaluci"),
    ("apoteka u Širokom Brijegu", "Široki Brijeg", "širokom brijegu"),
    ("pekara u Gradišci", "Gradiška", "gradišci"),
    ("pekara u Gradiški", "Gradiška", "gradiški"),
    ("muzej u Goraždu", "Goražde", "goraždu"),
    ("kafić u Tuzli", "Tuzla", "tuzli"),
    ("muzej u Brčkom", "Brčko", "brčkom"),
    ("skijanje na Palama", "Pale", "palama"),
    ("pumpa u Lukavcu", "Lukavac", "lukavcu"),
    ("Bihać hoteli", "Bihać", "bihać"),
])
def test_grammatical_cases(gaz, query, name, matched):
    r = gaz.extract(query)
    assert r.location is not None and r.location.canonical_name == name
    assert r.location.matched_text == matched
    assert r.location.level == "city" and r.location.default_radius_km == 5.0


# --------------------------------------------------------------------------- input without diacritics
@pytest.mark.parametrize("query, name, rest", [
    ("kafic u hadzicima", "Hadžići", "kafic"),
    ("apoteka u zepcu", "Žepče", "apoteka"),
    ("pekara na bascarsiji", "Baščaršija", "pekara"),
    ("hotel u sirokom brijegu", "Široki Brijeg", "hotel"),
    ("Banjaluka centar grada", "Banja Luka", "centar grada"),
])
def test_ascii_input(gaz, query, name, rest):
    r = gaz.extract(query)
    assert r.location.canonical_name == name
    assert r.clean == rest


# --------------------------------------------------------------------------- microlocations
def test_microlocation(gaz):
    r = gaz.extract("pita na Skenderiji")
    loc = r.location
    assert (loc.canonical_name, loc.level, loc.parent_city, loc.default_radius_km) == \
        ("Skenderija", "microlocation", "Sarajevo", 1.2)
    assert r.clean == "pita"


def test_microlocation_with_its_city(gaz):
    r = gaz.extract("pekara na Grbavici u Sarajevu")
    assert r.location.canonical_name == "Grbavica"
    assert r.clean == "pekara"                                    # both places and both prepositions removed


def test_microlocation_of_another_city_is_ignored(gaz):
    r = gaz.extract("kafić u centru Tuzle")
    assert r.location.canonical_name == "Tuzla"
    assert r.clean == "kafić u centru"


@pytest.mark.parametrize("query, name", [
    ("ćevapi na Ilidži", "Ilidža"), ("stan na Alipašinom Polju", "Alipašino Polje"),
    ("apoteka na Marijin Dvoru", "Marijin Dvor"), ("teretana na Boriku", "Borik"),
    ("kafić u centru Sarajeva", "Centar"), ("pekara na Koševu", "Koševo"), ("pijaca na Stupu", "Stup"),
])
def test_curated_microlocations(gaz, query, name):
    assert gaz.extract(query).location.canonical_name == name


def test_centar_needs_a_preposition(gaz):
    r = gaz.extract("tržni centar")
    assert r.location is None and r.clean == "tržni centar"
    assert gaz.extract("kafić u centru").location.canonical_name == "Centar"


# --------------------------------------------------------------------------- longest match
def test_longest_match_novi_grad_vs_grad(gaz):
    r = gaz.extract("pekara u Novom Gradu")
    assert r.location.canonical_name == "Novi Grad"
    assert r.clean == "pekara"
    assert gaz.extract("pekara u Gradu").location.canonical_name == "Grad"


def test_longest_match_istocno_sarajevo_vs_sarajevo(gaz):
    r = gaz.extract("hotel u Istočnom Sarajevu")
    assert r.location.canonical_name == "Istočno Sarajevo"
    assert r.clean == "hotel"
    assert gaz.extract("hotel u Sarajevu").location.canonical_name == "Sarajevo"


def test_longest_match_siroki_brijeg_vs_brijeg(gaz):
    assert gaz.extract("u Širokom Brijegu").location.canonical_name == "Široki Brijeg"
    assert gaz.extract("na Brijegu").location.canonical_name == "Brijeg"


def test_surface_forms_sorted_longest_first(gaz):
    lengths = [len(f) for f in gaz.surface_forms]
    assert lengths == sorted(lengths, reverse=True)


def test_two_cities_longest_wins_and_other_stays(gaz):
    r = gaz.extract("od Sarajeva do Mostara")
    assert r.location.canonical_name == "Sarajevo"
    assert r.clean == "od do mostara"


# --------------------------------------------------------------------------- stripping
def test_preposition_stripping(gaz):
    r = gaz.extract("restoran u Zenici")
    assert r.clean == "restoran"
    assert r.folded == "restoran"


@pytest.mark.parametrize("query, rest", [
    ("hotel near Mostar", "hotel"), ("hotel in Mostar", "hotel"), ("kafić blizu Tuzle", "kafić"),
    ("taxi iz Zenice", "taxi"), ("restoran kod Mostara", "restoran"), ("u Mostaru restoran", "restoran"),
    ("restoran Mostar", "restoran"), ("pekara u općini Žepče", "pekara"), ("pijaca u gradu Zenici", "pijaca"),
])
def test_preposition_and_admin_word_stripping(gaz, query, rest):
    assert gaz.extract(query).clean == rest


def test_preposition_not_removed_when_not_before_location(gaz):
    assert gaz.extract("kafa u šoljici Mostar").clean == "kafa u šoljici"


def test_place_inside_a_word_is_not_matched(gaz):
    r = gaz.extract("mostarska kafana, tuzlanski ćevapi")
    assert r.location is None
    assert r.clean == "mostarska kafana tuzlanski ćevapi"


def test_clean_and_folded_stay_in_sync_with_dj(gaz):
    r = gaz.extract("Đurđevak čorba u Hadžićima")
    assert r.clean == "đurđevak čorba"
    assert r.folded == "djurdjevak corba" == fold_diacritics(r.clean)


def test_only_location_leaves_clean_empty(gaz):
    r = gaz.extract("u Mostaru")
    assert r.location.canonical_name == "Mostar"
    assert (r.clean, r.folded) == ("", "")                        # the parser decides what to do with it


def test_no_location(gaz):
    r = gaz.extract("Najbolja pizza, 24/7!")
    assert r == GazetteerResult(location=None, clean="najbolja pizza 24/7", folded="najbolja pizza 24/7")


def test_cyrillic_and_normalized_query_input(gaz):
    r = gaz.extract("Апотека у Бањој Луци")
    assert r.location.canonical_name == "Banja Luka" and r.clean == "apoteka"
    assert gaz.extract(normalize_query("Апотека у Бањој Луци")) == r


def test_resolved_location_fields(gaz):
    loc = gaz.extract("pita na Skenderiji").location
    assert isinstance(loc, ResolvedLocation)
    assert {f.name for f in dataclasses.fields(loc)} == {f.name for f in dataclasses.fields(LocationEntry)} | {"matched_text"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        loc.lat = 0.0


def test_first_entry_wins_and_nominative_beats_inflected_form():
    a, b = city("Pala", 1.0, 1.0), city("Pale", 2.0, 2.0)          # "pala" is also a form of "Pale"
    gaz = CityGazetteer.from_entries([b, a])
    assert gaz.lookup("Pala") == a and gaz.lookup("Pale") == b
    gaz2 = CityGazetteer.from_entries([city("X", 0, 0), micro("x", "X", 1, 1)])
    assert gaz2.lookup("x").level == "city"


# --------------------------------------------------------------------------- parquet helpers
@pytest.mark.parametrize("raw, name", [
    ("Općina Novi Grad", "Novi Grad"), ("Opština Pale (RS)", "Pale"), ("Grad Mostar", "Mostar"),
    ('MZ "Bistrik"', "Bistrik"), ("Gomjenica / Gomjenica", "Gomjenica"), ("Grebnice (FBiH)", "Grebnice"),
    ("Sarajevo, Trnovo", "Sarajevo"), ("78000", None), ("", None), (None, None), ("Dražin Do b.b", None),
])
def test_clean_place_name(raw, name):
    assert clean_place_name(raw) == name


def test_from_parquet_with_microlocation_column(tmp_path):
    import pandas as pd
    rows = ([("Mostar", None, 43.34, 17.80)] * 5 + [("Mostar", "Luka", 43.35, 17.81)] * 3
            + [("Mostar", "Cernica", 43.343, 17.812)] * 3 + [(None, "Zahum", 43.33, 17.79)] * 2
            + [("Grad Mostar", None, 43.341, 17.805), ("78000", None, 0.0, 0.0), ("Jezero", None, 44.0, 17.0)])
    df = pd.DataFrame(rows, columns=["city", "suburb", "lat", "lon"]).assign(nlp_text="never read")
    path = tmp_path / "pois.parquet"
    df.to_parquet(path)
    gaz = CityGazetteer.from_parquet(path, include_curated=False,
                                     extra_microlocations=[micro("Rondo", "Mostar", 43.345, 17.80)])
    names = {e.canonical_name: e for e in gaz.entries}
    assert set(names) == {"Mostar", "Cernica", "Rondo"}    # "Luka" is ambiguous, Zahum < 3 POIs, Jezero ambiguous
    assert names["Mostar"].lat == pytest.approx(43.342)      # median of all 12 Mostar rows ("Grad Mostar" merged)
    assert names["Cernica"].level == "microlocation" and names["Cernica"].parent_city == "Mostar"
    assert gaz.extract("pekara na Cernici").location.default_radius_km == 1.2


# --------------------------------------------------------------------------- real data
@pytest.mark.parametrize("query, name, rest", [
    ("u Mostaru", "Mostar", ""), ("iz Sarajeva", "Sarajevo", ""), ("u Banjoj Luci", "Banja Luka", ""),
    ("u Banja Luci", "Banja Luka", ""), ("u Širokom Brijegu", "Široki Brijeg", ""), ("u Gradišci", "Gradiška", ""),
    ("u Goraždu", "Goražde", ""), ("u Tuzli", "Tuzla", ""), ("kafic u hadzicima", "Hadžići", "kafic"),
    ("apoteka u zepcu", "Žepče", "apoteka"), ("pekara na bascarsiji", "Baščaršija", "pekara"),
    ("pita na Skenderiji", "Skenderija", "pita"), ("hotel u Istočnom Sarajevu", "Istočno Sarajevo", "hotel"),
    ("restoran u Zenici", "Zenica", "restoran"), ("Farma u općini Glamoč", "Glamoč", "farma"),
    ("gdje da napunim elektrićno vozilo Olovo", "Olovo", "gdje da napunim elektrićno vozilo"),
])
def test_real_gazetteer(real, query, name, rest):
    r = real.extract(query)
    assert r.location is not None and r.location.canonical_name == name
    assert r.clean == rest


@pytest.mark.parametrize("query", ["jezero u blizini", "janje na ražnju", "tržni centar", "turbe u starom dijelu"])
def test_real_gazetteer_ignores_common_words(real, query):
    assert real.extract(query).location is None


def test_real_gazetteer_contents(real):
    names = {e.canonical_name for e in real.entries}
    assert {"Sarajevo", "Banja Luka", "Mostar", "Tuzla", "Brčko"} <= names
    assert "Banjaluka" not in names and "Brcko" not in names     # spellings merged, diacritics preferred
    sarajevo = next(e for e in real.entries if e.canonical_name == "Sarajevo")
    assert sarajevo.level == "city" and abs(sarajevo.lat - 43.86) < 0.05 and abs(sarajevo.lon - 18.41) < 0.07
    ilidza = [e for e in real.entries if e.canonical_name == "Ilidža"]
    assert real.lookup("Ilidža").level == "microlocation" and ilidza
