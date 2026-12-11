"""Verify sampling-instruction content while allowing its local filename to change."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from repro.config import PROJECT_ROOT
from repro.datasets.manifests import file_sha256

# Only this released split was built with the earlier wording and a 1000-question test.
V2_REFERENCE = PROJECT_ROOT / "manifests/hotpotqa-stratified-v2/hotpotqa.json"
V2_REFERENCE_SHA256 = "f676ea63dbe17cb666dee1708e6a79d78aeb043ce7f6287fd5e64d3f9f28cfc4"
CURRENT_INSTRUCTION_SHA256 = "da13133aa6ff4ca8f9511516ad887ad459d1fcd7de6cebdbefa269037a8de923"


def _has_instruction(source: dict[str, Any]) -> bool:
    instruction = source.get("instruction")
    return (
        isinstance(instruction, dict)
        and isinstance(instruction.get("path"), str)
        and bool(instruction["path"].strip())
        and isinstance(instruction.get("sha256"), str)
        and bool(instruction["sha256"])
    )


def same_source_after_instruction_rename(recorded: dict[str, Any], current: dict[str, Any]) -> bool:
    """Ignore only the instruction's location; compare every other provenance field exactly."""
    if not _has_instruction(recorded) or not _has_instruction(current):
        return False
    relocated = deepcopy(recorded)
    relocated["instruction"]["path"] = current["instruction"]["path"]
    return relocated == current


def verify_instruction(instruction: dict[str, Any], current_path: Path) -> None:
    """The configured file must retain the recorded exact bytes, regardless of filename."""
    if (
        not _has_instruction({"instruction": instruction})
        or instruction["sha256"] != file_sha256(current_path)
    ):
        raise ValueError("HotpotQA teacher instruction differs from the recorded protocol")

def instruction_versions(current_path: Path, reference: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    """Return the sampling and active identities; only the published v2 accepts revised wording."""
    current = {"path": current_path.name, "sha256": file_sha256(current_path)}
    if reference is None:
        return current, current
    content = reference.read_bytes() if reference.is_file() else b""
    digest = hashlib.sha256(content).hexdigest()
    if reference.resolve() == V2_REFERENCE.resolve() or digest == V2_REFERENCE_SHA256:
        if digest != V2_REFERENCE_SHA256:
            raise ValueError("HotpotQA v2 reference differs from the released manifest")
        recorded = json.loads(content)["source"]["instruction"]
        verify_instruction(recorded, PROJECT_ROOT / "docs/hotpot-split-v2-original.md")
        if current["sha256"] not in (recorded["sha256"], CURRENT_INSTRUCTION_SHA256):
            raise ValueError("HotpotQA teacher instruction differs from both released versions")
        return recorded, current
    return current, current
