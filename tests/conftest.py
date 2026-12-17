"""Shared fixtures for the retrieval and evaluation tests: a six-POI table, a bag-of-words embedding model and
a retriever over them (no data files or downloads needed)."""
import json

import numpy as np
import pandas as pd
import pytest

from geoir.query.gazetteer import CityGazetteer, city
from geoir.query.parser import RuleBasedQueryParser
from geoir.retrieval.encoder import QueryEncoder
from geoir.retrieval.retrieval import GeoRetriever

VOCAB = ["kafic", "apoteka", "restoran", "pekara"]


class BagOfWordsModel:
    """Embeds a text as normalized counts of VOCAB words; the "query: " prefix is ignored."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        out = []
        for t in texts:
            words = t.removeprefix("query: ").removeprefix("passage: ").split()
            v = np.array([sum(w.startswith(x) for w in words) for x in VOCAB], dtype=np.float32) + 1e-3
            out.append(v / np.linalg.norm(v))
        return np.array(out)


def poi(id_, name, text, city_, filters=None, opening_hours=None, merged=()):
    return {"id": id_, "primary_name": name, "primary_category": text.split()[0], "city": city_,
            "lat": 43.8, "lon": 18.4, "merged_ids": list(merged),
            "filters": json.dumps(filters) if filters else None, "opening_hours": opening_hours, "nlp_text": text}


TABLE = pd.DataFrame([
    poi(1, "Kafić A", "kafic", "Sarajevo", {"outdoor_seating": "yes"}),
    poi(2, "Kafić B", "kafic kafic", "Sarajevo", {"outdoor_seating": "yes", "smoking": "no"}),
    poi(3, "Kafić C", "kafic", "Mostar", {"outdoor_seating": "yes", "smoking": "no"}, merged=(30, 31)),
    poi(4, "Apoteka", "apoteka", "Sarajevo", None, opening_hours="24/7"),
    poi(5, "Apoteka 2", "apoteka", "Sarajevo", None, opening_hours="Mo-Fr 08:00-20:00"),
    poi(6, "Pekara", "pekara", None, {"takeaway": "yes;only", "payment:visa": "yes"}),
])



@pytest.fixture(scope="session")
def toy_table():
    return TABLE.copy()


@pytest.fixture(scope="session")
def bow_model():
    return BagOfWordsModel()


@pytest.fixture(scope="session")
def toy_retriever(bow_model):
    emb = bow_model.encode(list(TABLE["nlp_text"]))
    gaz = CityGazetteer.from_entries([city("Sarajevo", 43.86, 18.41), city("Mostar", 43.34, 17.81),
                                      city("Tuzla", 44.54, 18.68)])
    return GeoRetriever(TABLE, emb, RuleBasedQueryParser(gaz), QueryEncoder(model=bow_model))
