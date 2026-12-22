"""Gazetteer tests.

Most tests use the small hand-made gazetteer `gaz`; the `real` tests load data/processed/pois_clean.parquet and
are skipped when it is missing. Both fixtures are in conftest.py.
"""
import dataclasses

import pytest

from geoir.query import normalize_query
from geoir.query.gazetteer import (CityGazetteer, GazetteerResult, LocationEntry, ResolvedLocation, city,
                                   clean_place_name, generate_case_variants)
from geoir.query.normalize import fold_diacritics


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
    assert r.location.default_radius_km == 5.0


# --------------------------------------------------------------------------- input without diacritics
@pytest.mark.parametrize("query, name, rest", [
    ("kafic u hadzicima", "Hadžići", "kafic"),
    ("apoteka u zepcu", "Žepče", "apoteka"),
    ("cevapi na ilidzi", "Ilidža", "cevapi"),
    ("hotel u sirokom brijegu", "Široki Brijeg", "hotel"),
    ("Banjaluka centar grada", "Banja Luka", "centar grada"),
])
def test_ascii_input(gaz, query, name, rest):
    r = gaz.extract(query)
    assert r.location.canonical_name == name
    assert r.clean == rest


# --------------------------------------------------------------------------- neighbourhood words stay in the text
def test_neighbourhood_words_are_not_locations(gaz):
    r = gaz.extract("kafić u centru Tuzle")
    assert r.location.canonical_name == "Tuzla"
    assert r.clean == "kafić u centru"
    r = gaz.extract("pita na Skenderiji")
    assert r.location is None and r.clean == "pita na skenderiji"
    assert gaz.extract("tržni centar").location is None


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
    loc = gaz.extract("pita u Sarajevu").location
    assert isinstance(loc, ResolvedLocation)
    assert {f.name for f in dataclasses.fields(loc)} == {f.name for f in dataclasses.fields(LocationEntry)} | {"matched_text"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        loc.lat = 0.0


def test_first_entry_wins_and_nominative_beats_inflected_form():
    a, b = city("Pala", 1.0, 1.0), city("Pale", 2.0, 2.0)          # "pala" is also a form of "Pale"
    gaz = CityGazetteer.from_entries([b, a])
    assert gaz.lookup("Pala") == a and gaz.lookup("Pale") == b
    gaz2 = CityGazetteer.from_entries([city("X", 0, 0), city("x", 1, 1)])
    assert gaz2.lookup("x").lat == 0


# --------------------------------------------------------------------------- parquet helpers
@pytest.mark.parametrize("raw, name", [
    ("Općina Novi Grad", "Novi Grad"), ("Opština Pale (RS)", "Pale"), ("Grad Mostar", "Mostar"),
    ('MZ "Bistrik"', "Bistrik"), ("Gomjenica / Gomjenica", "Gomjenica"), ("Grebnice (FBiH)", "Grebnice"),
    ("Sarajevo, Trnovo", "Sarajevo"), ("78000", None), ("", None), (None, None), ("Dražin Do b.b", None),
])
def test_clean_place_name(raw, name):
    assert clean_place_name(raw) == name


def test_from_parquet(tmp_path):
    import pandas as pd
    rows = ([("Mostar", "Cernica", "Rondo", 43.34, 17.80)] * 5 + [(None, "Luka", None, 43.35, 17.81)]
            + [("Grad Mostar", None, None, 43.341, 17.805), ("78000", None, None, 0.0, 0.0),
               ("Jezero", None, None, 44.0, 17.0)])
    df = pd.DataFrame(rows, columns=["city", "settlement", "suburb", "lat", "lon"]).assign(nlp_text="never read")
    path = tmp_path / "pois.parquet"
    df.to_parquet(path)
    gaz = CityGazetteer.from_parquet(path)
    names = {e.canonical_name: e for e in gaz.entries}
    # settlement names become cities too; "Luka" and "Jezero" are ambiguous, "78000" is not a name,
    # and other columns ("suburb") are never read
    assert set(names) == {"Mostar", "Cernica"}
    assert names["Mostar"].lat == pytest.approx(43.34)       # median of all 6 Mostar rows ("Grad Mostar" merged)
    assert gaz.extract("pekara u Cernici").location.default_radius_km == 5.0


# --------------------------------------------------------------------------- real data
@pytest.mark.parametrize("query, name, rest", [
    ("u Mostaru", "Mostar", ""), ("iz Sarajeva", "Sarajevo", ""), ("u Banjoj Luci", "Banja Luka", ""),
    ("u Banja Luci", "Banja Luka", ""), ("u Širokom Brijegu", "Široki Brijeg", ""), ("u Gradišci", "Gradiška", ""),
    ("u Goraždu", "Goražde", ""), ("u Tuzli", "Tuzla", ""), ("kafic u hadzicima", "Hadžići", "kafic"),
    ("apoteka u zepcu", "Žepče", "apoteka"), ("ćevapi na Ilidži", "Ilidža", "ćevapi"),
    ("hotel u Istočnom Sarajevu", "Istočno Sarajevo", "hotel"),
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
    assert abs(sarajevo.lat - 43.86) < 0.05 and abs(sarajevo.lon - 18.41) < 0.07
    assert real.lookup("Ilidža").canonical_name == "Ilidža"              # municipality, matched as a city
    assert real.extract("pita na Skenderiji").location is None           # neighbourhoods are not in the gazetteer


# --------------------------------------------------------------------------- neighbourhoods
def test_from_frame_neighbourhoods_get_a_small_radius_and_never_shadow_a_city():
    import pandas as pd
    df = pd.DataFrame({
        "lat": [43.856, 43.857, 43.855, 43.34, 43.86, 44.20, 43.35],
        "lon": [18.410, 18.411, 18.412, 17.81, 18.42, 17.90, 17.80],
        "city": ["Sarajevo", "Sarajevo", "Sarajevo", "Mostar", "Sarajevo", "Zenica", "Mostar"],
        "neighbourhood": ["Skenderija", "MZ \"Skenderija\"", "Skenderija", "Mostar", "Mahala", "Mahala", None],
    })
    gaz = CityGazetteer.from_frame(df)
    sken = gaz.lookup("Skenderiji")
    assert sken.canonical_name == "Skenderija" and sken.kind == "neighbourhood" and sken.default_radius_km == 1.5
    assert gaz.lookup("Mostar").kind == "city" and gaz.lookup("Mostar").default_radius_km == 5.0
    assert gaz.lookup("Mahala") is None                                     # Sarajevo + Zenica: not one place
    assert any(c == "neighbourhood" and n == "Mahala" and w.startswith("spread") for c, n, w in gaz.skipped)
    r = gaz.extract("kafić na Skenderiji")
    assert r.location.kind == "neighbourhood" and r.clean == "kafić"
