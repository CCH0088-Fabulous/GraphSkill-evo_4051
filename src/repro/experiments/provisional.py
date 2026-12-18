# 预检当前 HotpotQA 固定分层协议并编排正式开发。保持历史配置标识和来源，供 C 核对 300/150/1000 划分。
"""Validate the frozen 300/150/1000 HotpotQA protocol for development."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from repro.config import load_config, resolve_path
from repro.datasets.io import load_split
from repro.datasets.manifests import verify_manifest, verify_manifest_reference
from repro.datasets.protocol import instruction_versions
from repro.experiments.formal import run_comparison_batch, validate_original_protocol

_SIZES = {"train": 300, "val": 150, "test": 1000}
_DIFFICULTIES = {
    "train": dict.fromkeys(("easy", "medium", "hard"), 100),
    "val": dict.fromkeys(("easy", "medium", "hard"), 50),
}


def load_provisional_config(
    path: str | Path, overrides: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # 接收配置路径和覆盖项，校验模型、正式分区、难度分布和抽样说明，返回配置与来源记录。
    """Verify fixed IDs, stratification, instruction provenance and disabled test inference."""
    config = load_config(path, overrides, presets=["course", "hotpotqa.provisional"])
    if config["experiment"]["profile"] != "custom" or config["experiment"]["allow_test"]:
        raise ValueError("Provisional development requires custom profile and test disabled")
    if config["model"]["backend"] != "transformers":
        raise ValueError("Provisional HotpotQA comparisons require the shared Transformers model")
    if config["data"]["dataset"] != "hotpotqa" or not config["data"].get("manifest"):
        raise ValueError("Provisional HotpotQA requires its recorded dataset identity")
    root = resolve_path(config["data"]["split_dir"])
    manifest = verify_manifest(root)
    verify_manifest_reference(manifest, resolve_path(config["data"]["manifest"]))
    if (
        manifest["dataset"] != "hotpotqa" or manifest.get("synthetic")
        or {split: info["count"] for split, info in manifest["splits"].items()} != _SIZES
    ):
        raise ValueError("Provisional HotpotQA requires real fixed 300/150/1000 partitions")
    source = manifest.get("source", {})
    if (
        source.get("kind") != "official_public_stratified"
        or source.get("config") != "distractor"
        or source.get("protocol_status") != "provisional"
        or source.get("course_split_verified") is not False
        or source.get("test_count_resolution") != "1000_user_specified"
    ):
        raise ValueError("HotpotQA must retain its provisional stratified distractor provenance")
    sampling = source.get("sampling", {})
    if (
        sampling.get("method") != "sha256_seeded_id_rank_v1"
        or sampling.get("difficulty_counts") != _DIFFICULTIES
        or sampling.get("test_count") != 1000
        or sampling.get("seed") != manifest["seed"]
        or manifest["seed"] != config["preparation"]["seed"]
    ):
        raise ValueError("HotpotQA sampling does not match the fixed stratified protocol")
    # 分区清单中的难度声明还要用实际样本验证，防止只有总题数吻合。
    for split, expected in _DIFFICULTIES.items():
        examples = load_split(root, split, dataset="hotpotqa")
        counts = Counter(example.metadata.get("level") for example in examples)
        if counts != expected:
            raise ValueError(f"HotpotQA {split} difficulty counts differ from the stratified protocol")
    instruction = source.get("instruction", {})
    path = resolve_path(config["preparation"]["hotpotqa_protocol_file"])
    resolved, active = instruction_versions(path, resolve_path(config["data"]["manifest"]))
    if instruction.get("sha256") != resolved["sha256"]:
        raise ValueError("HotpotQA teacher instruction differs from the recorded protocol")
    if active["sha256"] != instruction["sha256"]:
        source = {**source, "current_instruction": active}
    validate_original_protocol(config)
    return config, source


def run_provisional(
    path: str | Path = "config.yaml",
    overrides: list[str] | None = None,
    *,
    seeds: list[int] | None = None,
) -> Path:
    # 接收配置路径、可选覆盖项和种子，组织只用训练和验证的正式 HotpotQA 开发，返回批次目录。
    """Run only validation comparisons; the 1000 held-out questions remain unqueried."""
    config, source = load_provisional_config(path, overrides)
    protocol = {
        "status": "provisional",
        "sizes": _SIZES,
        "instruction": source["instruction"],
        "sampling": source["sampling"],
        "test_count_resolution": source["test_count_resolution"],
        "pending_confirmation": ["scope versus PDF 100/30/50 cap"],
    }
    if "current_instruction" in source:
        protocol["current_instruction"] = source["current_instruction"]
    return run_comparison_batch(
        {"hotpotqa": config},
        seeds=seeds,
        folder="provisional-hotpotqa",
        purpose="member_a_provisional_hotpotqa_development_comparison",
        protocol=protocol,
    )
