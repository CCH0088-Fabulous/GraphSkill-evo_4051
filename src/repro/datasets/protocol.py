# 核对 HotpotQA 抽样依据的文档指纹。当前说明与历史抽样说明都在需要时保留，以便复核原始划分。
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
    # 接收来源字典，返回其中是否含有可用的抽样说明文件名与摘要字段。
    instruction = source.get("instruction")
    return (
        isinstance(instruction, dict)
        and isinstance(instruction.get("path"), str)
        and bool(instruction["path"].strip())
        and isinstance(instruction.get("sha256"), str)
        and bool(instruction["sha256"])
    )


def same_source_after_instruction_rename(recorded: dict[str, Any], current: dict[str, Any]) -> bool:
    # 接收历史来源和当前来源，把历史说明路径映射到当前位置后返回两份来源是否一致。
    """Ignore only the instruction's location; compare every other provenance field exactly."""
    if not _has_instruction(recorded) or not _has_instruction(current):
        return False
    relocated = deepcopy(recorded)
    relocated["instruction"]["path"] = current["instruction"]["path"]
    return relocated == current


def verify_instruction(instruction: dict[str, Any], current_path: Path) -> None:
    # 接收记录的说明信息和本地实际路径，校验原始文件指纹，失败时抛出异常。
    """The configured file must retain the recorded exact bytes, regardless of filename."""
    if (
        not _has_instruction({"instruction": instruction})
        or instruction["sha256"] != file_sha256(current_path)
    ):
        raise ValueError("HotpotQA teacher instruction differs from the recorded protocol")

def instruction_versions(current_path: Path, reference: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    # 接收当前说明路径与可选参考清单，返回抽样当时的说明身份和当前使用的说明身份。
    """Return the sampling and active identities; only the published v2 accepts revised wording."""
    current = {"path": current_path.name, "sha256": file_sha256(current_path)}
    if reference is None:
        return current, current
    content = reference.read_bytes() if reference.is_file() else b""
    digest = hashlib.sha256(content).hexdigest()
    # 只有与已发布 v2 对应的固定清单才允许两份说明用于同一套题。
    if reference.resolve() == V2_REFERENCE.resolve() or digest == V2_REFERENCE_SHA256:
        if digest != V2_REFERENCE_SHA256:
            raise ValueError("HotpotQA v2 reference differs from the released manifest")
        recorded = json.loads(content)["source"]["instruction"]
        verify_instruction(recorded, PROJECT_ROOT / "docs/hotpot-split-v2-original.md")
        if current["sha256"] not in (recorded["sha256"], CURRENT_INSTRUCTION_SHA256):
            raise ValueError("HotpotQA teacher instruction differs from both released versions")
        return recorded, current
    return current, current
