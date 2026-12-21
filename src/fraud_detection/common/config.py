"""Typed YAML configuration loading. Unknown or missing keys are errors."""

from __future__ import annotations

from pathlib import Path

import msgspec
import yaml


def load_yaml[T](path: str | Path, schema: type[T]) -> T:
    """Read a YAML file and validate it against a msgspec Struct type."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return msgspec.convert(raw, schema)
