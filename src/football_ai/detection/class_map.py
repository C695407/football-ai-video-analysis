"""Map model class names onto the labels stored in ``detections.jsonl``."""

from __future__ import annotations

from collections.abc import Mapping


def normalize_class_name(name: str) -> str:
    """Lower-case a class name and collapse internal whitespace."""

    return " ".join(name.strip().lower().split())


def compile_class_map(class_map: Mapping[str, str]) -> dict[str, str]:
    """Return a lookup from normalized model class name to output label."""

    compiled: dict[str, str] = {}
    for raw_key, raw_value in class_map.items():
        key = normalize_class_name(str(raw_key))
        value = str(raw_value).strip()
        if key and value:
            compiled[key] = value
    return compiled


def map_class_name(raw_name: str, compiled: Mapping[str, str]) -> str | None:
    """Return the output label for ``raw_name``, or ``None`` when it is unmapped."""

    return compiled.get(normalize_class_name(raw_name))
