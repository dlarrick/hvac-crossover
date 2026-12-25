"""Pure-Python dataclass serialization and declarative field-mapping helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any

# Each spec entry maps an output key to either:
#   - a source key/attribute name (`str`), or
#   - `(source_key, default_or_callable)` where a callable transforms the raw value
#     and a non-callable acts as a fallback when the raw value is None/missing.
FieldSpec = str | tuple[str, Any] | tuple[str, Any, Callable[[Any], Any]]


def serialize_value(value: Any) -> Any:
    """Recursively convert enums, tuples, nested models, and containers to JSON-safe values."""
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if isinstance(value, dict):
        return {(k.value if isinstance(k, Enum) else k): serialize_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [serialize_value(item) for item in value]
    return value


def serialize_dataclass(
    obj: Any,
    *,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    rename: Mapping[str, str] | None = None,
    transforms: Mapping[str, Callable[[Any], Any]] | None = None,
    omit_none: bool = False,
) -> dict[str, Any]:
    """Serialize a dataclass instance to a JSON-safe dict with optional filtering/renaming."""
    if not is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"Expected a dataclass instance, got {type(obj).__name__}")

    include_order = list(include) if include is not None else None
    include_set = set(include_order) if include_order is not None else None
    exclude_set = set(exclude) if exclude is not None else set()
    rename_map = rename or {}
    transform_map = transforms or {}

    field_names = (
        include_order if include_order is not None else [f.name for f in fields(obj) if not f.name.startswith("_")]
    )

    out: dict[str, Any] = {}
    for name in field_names:
        if include_set is not None and name not in include_set:
            continue
        if name in exclude_set:
            continue
        raw = getattr(obj, name)
        if omit_none and raw is None:
            continue
        val = transform_map[name](raw) if name in transform_map else serialize_value(raw)
        if omit_none and val is None:
            continue
        out[rename_map.get(name, name)] = val
    return out


def project_mapping(
    src: Any,
    spec: Mapping[str, FieldSpec],
    *,
    omit_none: bool = False,
) -> dict[str, Any]:
    """Project fields from a dict or object using a declarative output-key spec."""
    is_mapping = isinstance(src, Mapping)
    out: dict[str, Any] = {}
    for out_key, rule in spec.items():
        if isinstance(rule, str):
            raw = src.get(rule) if is_mapping else getattr(src, rule, None)
            val = serialize_value(raw)
        elif len(rule) == 2:
            src_key, second = rule
            raw = src.get(src_key) if is_mapping else getattr(src, src_key, None)
            if callable(second):
                val = second(raw)
            else:
                val = serialize_value(second if raw is None else raw)
        else:
            src_key, default, transform = rule
            raw = src.get(src_key) if is_mapping else getattr(src, src_key, None)
            val = transform(default if raw is None else raw)
        if omit_none and val is None:
            continue
        out[out_key] = val
    return out
