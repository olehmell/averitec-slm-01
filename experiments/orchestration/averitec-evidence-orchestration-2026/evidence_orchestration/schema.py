"""JSON Schema subset shared by constrained decoding (XGrammar) and host validation."""

from __future__ import annotations


class InvalidOutput(ValueError):
    """A model output or tool request that breaks the stage contract."""


TEXT = {"type": "string", "minLength": 1, "maxLength": 2000}


def obj(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def arr(items: dict, minimum: int = 0, maximum: int = 16) -> dict:
    return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}


def enum(values) -> dict:
    return {"type": "string", "enum": sorted(set(values))}


def const(value: str) -> dict:
    return {"type": "string", "enum": [value]}


def outline(schema: dict) -> str:
    """Compact human-readable form of a schema for the prompt; passage-ref enums collapse to a label."""
    import json
    import re

    if "anyOf" in schema:
        return " OR ".join(outline(option) for option in schema["anyOf"])
    kind = schema.get("type")
    if kind == "object":
        return "{" + ", ".join(f'"{k}": {outline(v)}' for k, v in schema["properties"].items()) + "}"
    if kind == "array":
        if schema.get("maxItems") == 0:
            return "[]"
        return f"[{outline(schema['items'])}, ... at most {schema['maxItems']}]"
    if kind == "boolean":
        return "true or false"
    values = schema.get("enum")
    if values is None:
        return "text"
    if len(values) == 1:
        return json.dumps(values[0])
    if all(re.fullmatch(r"P\d+", v) for v in values):
        return "a P-reference listed above"
    return " | ".join(json.dumps(v) for v in values)


def validate(value, schema: dict, path: str = "$") -> None:
    if "anyOf" in schema:
        errors = []
        for option in schema["anyOf"]:
            try:
                validate(value, option, path)
                return
            except InvalidOutput as exc:
                errors.append(str(exc))
        raise InvalidOutput(f"{path}: no schema branch matches ({'; '.join(errors)})")
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise InvalidOutput(f"{path}: expected object")
        properties = schema.get("properties", {})
        missing = set(schema.get("required", [])) - value.keys()
        extra = value.keys() - properties.keys() if schema.get("additionalProperties") is False else set()
        if missing or extra:
            raise InvalidOutput(f"{path}: missing {sorted(missing)} extra {sorted(extra)}")
        for key, item in value.items():
            validate(item, properties[key], f"{path}.{key}")
    elif kind == "array":
        if not isinstance(value, list):
            raise InvalidOutput(f"{path}: expected array")
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            raise InvalidOutput(f"{path}: {len(value)} items outside bounds")
        for i, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{i}]")
    elif kind == "string":
        if not isinstance(value, str):
            raise InvalidOutput(f"{path}: expected string")
        if "enum" in schema and value not in schema["enum"]:
            raise InvalidOutput(f"{path}: {value!r} not allowed")
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value)):
            raise InvalidOutput(f"{path}: string length outside bounds")
        if not value.strip() and schema.get("minLength", 0) > 0:
            raise InvalidOutput(f"{path}: blank string")
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise InvalidOutput(f"{path}: expected boolean")
    else:
        raise ValueError(f"unsupported schema at {path}: {schema}")
