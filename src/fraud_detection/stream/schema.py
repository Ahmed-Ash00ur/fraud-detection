"""The tables of the live system. Every program that uses them creates them when it starts."""

from pathlib import Path

SCHEMA = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
