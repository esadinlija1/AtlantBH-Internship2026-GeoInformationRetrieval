"""Shared fixtures for the query tests.

`gaz` is a small hand-made gazetteer (no data needed); `real` is built from data/processed/pois_clean.parquet and
skips the test when the file is missing (data/ is not in git).
"""
import pytest

from geoir.query.gazetteer import DEFAULT_PARQUET, CityGazetteer, city

GAZETTEER_ENTRIES = [
    city("Ilidža", 43.8298, 18.3082),
    city("Sarajevo", 43.8563, 18.4131), city("Istočno Sarajevo", 43.8203, 18.3540), city("Mostar", 43.3438, 17.8078),
    city("Banja Luka", 44.7722, 17.1910), city("Široki Brijeg", 43.3830, 17.5940), city("Gradiška", 45.1450, 17.2540),
    city("Goražde", 43.6680, 18.9760), city("Tuzla", 44.5384, 18.6763), city("Zenica", 44.2034, 17.9077),
    city("Hadžići", 43.8230, 18.2020), city("Žepče", 44.4260, 18.0380), city("Novi Grad", 45.0490, 16.3780),
    city("Grad", 44.0000, 17.0000), city("Brijeg", 43.5000, 17.5000), city("Bihać", 44.8169, 15.8708),
    city("Lukavac", 44.5420, 18.5260), city("Brčko", 44.8726, 18.8098), city("Pale", 43.8170, 18.5690),
]


@pytest.fixture(scope="session")
def gaz():
    return CityGazetteer.from_entries(GAZETTEER_ENTRIES)


@pytest.fixture(scope="session")
def real():
    if not DEFAULT_PARQUET.exists():
        pytest.skip("data/processed/pois_clean.parquet not available")
    return CityGazetteer.from_parquet()
