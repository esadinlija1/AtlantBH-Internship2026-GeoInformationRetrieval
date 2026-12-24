"""Learned query understanding (production inference only, no training dependencies).

* `intent_classifier`: `IntentClassifier`, a linear layer over the frozen e5 query embedding (5 intents).
* `ner_extractor`: `NERExtractor`, a placeholder for slot extraction (month 3).
"""
from geoir.nlu.intent_classifier import (DEFAULT_ARTIFACT, INTENT_CLASSES, IntentClassifier,
                                         IntentPrediction)
from geoir.nlu.ner_extractor import SLOT_TYPES, Entity, NERExtractor

__all__ = ["DEFAULT_ARTIFACT", "INTENT_CLASSES", "IntentClassifier", "IntentPrediction",
           "SLOT_TYPES", "Entity", "NERExtractor"]
