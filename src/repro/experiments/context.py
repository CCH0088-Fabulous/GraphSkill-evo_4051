# 统一构建运行上下文、写下来源快照并在运行结束时结算。C 可据此把预测对应到固定数据、模型、代码和用量。
"""Prepare one isolated run with frozen data, environment, and source snapshots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from repro.artifacts.model_identity import capture_model_identity
from repro.artifacts.provenance import environment_snapshot, source_snapshot
from repro.artifacts.store import RunStore
from repro.config import PROJECT_ROOT, resolve_path
from repro.datasets.manifests import COURSE_LIMITS, verify_manifest, verify_manifest_reference
from repro.inference.accounting import UsageLedger
from repro.inference.client import ChatClient
from repro.inference.offline import OfflineClient


def prepare_run(config: dict[str, Any], *, offline: bool = False) -> tuple[RunStore, Any]:
    # 接收实验配置和离线开关，核对数据与模型身份，建立证据存储及计量客户端，返回两者。
    data_root = resolve_path(config["data"]["split_dir"])
    manifest = verify_manifest(data_root)
    if manifest["dataset"] != config["data"]["dataset"]:
        raise ValueError("Configured dataset does not match the frozen manifest")
    if config["data"].get("manifest"):
        verify_manifest_reference(manifest, resolve_path(config["data"]["manifest"]))
    is_synthetic = bool(manifest.get("synthetic"))
    if offline and not is_synthetic:
        raise ValueError("Offline fixture backend can only be used with synthetic data")
    if is_synthetic != (config["experiment"]["profile"] == "synthetic"):
        raise ValueError("Synthetic datasets require experiment.profile=synthetic and vice versa")
    if config["experiment"]["profile"] == "course":
        for split, limit in COURSE_LIMITS.items():
            if manifest["splits"][split]["count"] > limit:
                raise ValueError(f"Course profile: {split} contains more than {limit} examples")
    # 数据身份确认后保存模型及源码指纹，后续可以对照每次运行所用的具体版本。
    identity = capture_model_identity(config["model"], synthetic=is_synthetic)
    output_root = resolve_path(config["experiment"]["output_root"])
    store = RunStore(output_root / "offline" if offline else output_root)
    store.save_snapshot(config, environment_snapshot(offline=offline), source_snapshot())
    store.save_json("data_manifest.json", manifest)
    store.save_json("model_identity.json", identity)
    store.record_event("data_verified", dataset=manifest["dataset"], synthetic=is_synthetic)
    budget = config["budget"]
    ledger = UsageLedger(
        max_calls=budget["max_calls"],
        max_completion_tokens=budget["max_completion_tokens"],
        sink=lambda row: store.append_jsonl("calls.jsonl", row),
    )
    client = (
        OfflineClient(ledger)
        if offline
        else ChatClient(
            config["model"],
            ledger,
            seed=config["experiment"]["seed"],
        )
    )
    return store, client


def require_allowed_split(config: dict[str, Any], split: str) -> None:
    # 接收配置与分区名，验证分区存在且测试读取已获显式开启。验证失败时抛出异常。
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split}")
    if split == "test" and not config["experiment"]["allow_test"]:
        raise ValueError(
            "Held-out test is disabled. Freeze methods/settings before setting experiment.allow_test=true"
        )


def verify_run_service(store: RunStore, client: Any, *, offline: bool) -> None:
    # 接收运行存储和客户端。真实运行保存服务核验结果，离线运行保存合成标志。
    if offline:
        store.save_json("service.json", {"synthetic": True, "model_loaded": False})
    else:
        store.save_json("service.json", client.verify_service())


def finish_run(
    store: RunStore, client: Any, result: dict[str, Any], *, error: Exception | None = None
) -> None:
    # 接收运行存储、客户端、结果和可选异常，汇总账本及失败、截断状态，写入摘要并关闭客户端。
    prediction_file = store.path / "predictions.jsonl"
    predictions = (
        [
            json.loads(line)
            for line in prediction_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if prediction_file.is_file()
        else []
    )
    failures = sum(row["status"] == "error" for row in predictions)
    summary = {
        **result,
        "usage": client.ledger.summary(),
        "run_id": store.run_id,
        "status": "failed" if error else ("completed_with_errors" if failures else "completed"),
        "failed_predictions": failures,
        "truncated_predictions": sum(bool(row.get("output_truncated")) for row in predictions),
        "saved_predictions": len(predictions),
        "error": str(error) if error else None,
    }
    store.save_json("run_summary.json", summary)
    store.record_event("run_failed" if error else "run_completed", error=str(error) if error else None)
    client.close()


def skill_path(config: dict[str, Any]) -> Path:
    # 接收配置，返回指定的初始技能路径，未单独指定时返回数据集默认技能位置。
    explicit = config["experiment"]["initial_skill"]
    if explicit:
        return resolve_path(explicit)
    if config["data"]["dataset"] == "searchqa":
        return PROJECT_ROOT / "third_party/GraphSkillEvo/graphskillevo/initial_skills/searchqa/init_skill.md"
    return PROJECT_ROOT / "skills/hotpotqa/initial.md"
