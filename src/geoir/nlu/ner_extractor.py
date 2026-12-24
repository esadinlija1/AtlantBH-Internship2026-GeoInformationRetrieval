"""Named-entity (slot) extraction from search queries: a placeholder, planned for month 3.

Planned slots (span labels over the query text):

* ``POI_NAME``     a proper name of one place            "Gazi Husrev-begova džamija", "pekara Kaiser"
* ``CATEGORY``     a type of place                         "kafić", "apoteka", "benzinska pumpa"
* ``LOCATION``     a city, municipality or neighbourhood   "u Mostaru", "na Skenderiji"
* ``SPATIAL_REL``  a spatial relation to the user/place    "blizu mene", "u krugu od 2 km", "najbliža"
* ``ATTRIBUTE``    a feature the place must have           "sa baštom", "gdje mogu platiti karticom"
* ``TIME_EXPR``    a time constraint                       "sada otvoreno", "nedjeljom", "poslije 22h"

The extractor is meant to replace (or back up) the rule-based parts of `geoir.query.parser`
(gazetteer, filter rules, near-intent keywords) and to feed the same `ParsedQuery` fields; the intent from
`geoir.nlu.intent_classifier.IntentClassifier` will decide which slots are expected. Like the intent classifier,
inference must not depend on training libraries.
"""
from __future__ import annotations

from dataclasses import dataclass

SLOT_TYPES: tuple[str, ...] = ("POI_NAME", "CATEGORY", "LOCATION", "SPATIAL_REL", "ATTRIBUTE", "TIME_EXPR")


@dataclass(frozen=True)
class Entity:
    """One extracted slot: `text[start:end]` of the query, with its label and a confidence in [0, 1]."""
    label: str
    text: str
    start: int
    end: int
    confidence: float = 1.0


class NERExtractor:
    """Placeholder for the month-3 slot extractor; every method raises `NotImplementedError`.

    Planned interface:

    * ``NERExtractor(path)`` loads a trained artifact (e.g. ``artifacts/ner.joblib`` or a token-classification
      model folder);
    * ``extract(query) -> list[Entity]`` returns non-overlapping spans with labels from `SLOT_TYPES`;
    * ``extract_from_tokens(tokens, embeddings)`` will allow reusing token embeddings that are already computed.
    """

    slot_types = SLOT_TYPES

    def __init__(self, path: str | None = None):
        self.path = path

    def extract(self, query: str) -> list[Entity]:
        raise NotImplementedError("NERExtractor is planned for month 3; use geoir.query.parser for now")

    def extract_from_tokens(self, tokens: list[str], embeddings=None) -> list[Entity]:
        raise NotImplementedError("NERExtractor is planned for month 3; use geoir.query.parser for now")
