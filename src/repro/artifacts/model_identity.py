"""Freeze the exact local model and inference runtime used by a real run."""

from __future__ import annotations

from typing import Any

from repro.config import resolve_path


def capture_model_identity(settings: dict[str, Any], *, synthetic: bool) -> dict[str, Any]:
    if synthetic:
        return {"synthetic_data_run": True, "model_file_hash_skipped": True}
    from repro.artifacts.transformers_identity import fingerprint_directory

    return fingerprint_directory(resolve_path(settings["local_path"]))
