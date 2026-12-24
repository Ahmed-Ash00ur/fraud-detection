"""Which model is live, and every model that ever was.

The first model lies directly in the registry folder. Later ones get a folder of their own that is
never changed again. `live.json` names the one in service; replacing that file is the switch, so
going back to an earlier model is the same step.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import msgspec

from fraud_detection.models.train_lgbm import Calibrator, Model


def version_of(onnx: bytes) -> str:
    return hashlib.sha256(onnx).hexdigest()[:12]


class ModelFiles(msgspec.Struct, frozen=True):
    """What scoring needs."""

    onnx: bytes
    calibrator: Calibrator

    @property
    def version(self) -> str:
        return version_of(self.onnx)


class Registry:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._pointer = directory / "live.json"

    def first_version(self) -> str:
        path = self.directory / "model.onnx"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run `make export`")
        return version_of(path.read_bytes())

    def live_version(self) -> str:
        try:
            return str(json.loads(self._pointer.read_text())["version"])
        except FileNotFoundError:
            return self.first_version()

    def folder(self, version: str) -> Path:
        path = self.directory / "versions" / version
        if path.is_dir():
            return path
        if version == self.first_version():
            return self.directory
        raise FileNotFoundError(f"the registry has no model {version}")

    def files(self, version: str) -> ModelFiles:
        folder = self.folder(version)
        raw = (folder / "calibrator.json").read_bytes()
        found = ModelFiles(
            (folder / "model.onnx").read_bytes(), msgspec.json.decode(raw, type=Calibrator)
        )
        if found.version != version:
            raise ValueError(f"the files of model {version} have changed")
        return found

    def model(self, version: str) -> Model:
        """The LightGBM form, for explanations and training."""
        return Model.load(self.folder(version))

    def add(self, model: Model, onnx: bytes, metadata: dict[str, Any]) -> str:
        """Store a model without putting it into service."""
        version = version_of(onnx)
        final = self.directory / "versions" / version
        if final.is_dir():
            return version
        draft = final.with_name(f".{version}.{os.getpid()}")
        shutil.rmtree(draft, ignore_errors=True)
        model.save(draft)
        (draft / "model.onnx").write_bytes(onnx)
        (draft / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        draft.rename(final)  # so a folder with a version for a name is always complete
        return version

    def activate(self, version: str) -> None:
        """Put a stored model into service. Running programs follow within about a second."""
        self.files(version)  # raises if anything is missing or damaged
        draft = self._pointer.with_suffix(f".{os.getpid()}")
        draft.write_text(json.dumps({"version": version}) + "\n")
        draft.replace(self._pointer)

    def reset(self) -> None:
        """Back to the first model, after that one was trained again."""
        self._pointer.unlink(missing_ok=True)
