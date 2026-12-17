"""Fixed language resources shipped with the package.

`category_labels_bs.json`: Bosnian / Croatian / Serbian words for OSM categories ("amenity=cafe" -> kafić, kafana,
...). A key is one `key=value` condition or several joined by " & " that must all hold, e.g.
"amenity=place_of_worship & religion=muslim" -> džamija.

    >>> rules = category_label_rules()
    >>> labels_for({"amenity": "place_of_worship", "religion": "muslim"}, rules)
    ['bogomolja', 'vjerski objekat', 'džamija', 'mesdžid']
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

RESOURCES_DIR = Path(__file__).resolve().parent
CATEGORY_LABELS_PATH = RESOURCES_DIR / "category_labels_bs.json"


@dataclass(frozen=True)
class LabelRule:
    conditions: tuple[tuple[str, str], ...]     # (tag key, value) pairs that must all hold
    labels: tuple[str, ...]


def _parse_key(key: str) -> tuple[tuple[str, str], ...]:
    conditions = []
    for part in key.split("&"):
        k, sep, v = part.strip().partition("=")
        if not sep or not k or not v:
            raise ValueError(f"bad category label key {key!r}: expected 'key=value' or 'k1=v1 & k2=v2'")
        conditions.append((k.strip(), v.strip()))
    return tuple(conditions)


@lru_cache(maxsize=None)
def category_label_rules(path: Path = CATEGORY_LABELS_PATH) -> tuple[LabelRule, ...]:
    """The rules of the labels file, in file order; labels lowercased."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(LabelRule(_parse_key(k), tuple(label.strip().lower() for label in labels))
                 for k, labels in data["labels"].items())


@lru_cache(maxsize=None)
def category_labels_sha256(path: Path = CATEGORY_LABELS_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tag_has(tags: Mapping, key: str, value: str) -> bool:
    v = tags.get(key)
    if isinstance(v, str):
        return value in {p.strip().lower() for p in v.split(";")}
    if isinstance(v, (list, tuple)):
        return value in {str(p).strip().lower() for p in v}
    return False


@lru_cache(maxsize=None)
def _rules_by_first_condition(rules: tuple[LabelRule, ...]) -> dict[tuple[str, str], list[tuple[int, LabelRule]]]:
    index: dict[tuple[str, str], list[tuple[int, LabelRule]]] = {}
    for i, rule in enumerate(rules):
        index.setdefault(rule.conditions[0], []).append((i, rule))
    return index


def _tag_values(v: object) -> list[str]:
    if isinstance(v, str):
        return [p.strip().lower() for p in v.split(";")]
    if isinstance(v, (list, tuple)):
        return [str(p).strip().lower() for p in v]
    return []


def labels_for(tags: Mapping, rules: tuple[LabelRule, ...] | None = None) -> list[str]:
    """Labels of every rule whose conditions all hold for these tags, in file order, without repeats."""
    rules = category_label_rules() if rules is None else rules
    index = _rules_by_first_condition(rules)
    hits = [(i, rule) for k, v in tags.items() for value in _tag_values(v) for i, rule in index.get((k, value), ())]
    out: dict[str, None] = {}
    for _, rule in sorted(hits, key=lambda h: h[0]):
        if all(_tag_has(tags, k, v) for k, v in rule.conditions[1:]):
            out.update(dict.fromkeys(rule.labels))
    return list(out)
