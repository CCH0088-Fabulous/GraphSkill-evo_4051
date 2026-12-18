# 从已选技能和历史运行组装固定 50 题的 A30 比较计划。逐项核对环境和来源，写清哪些结果将新跑、哪些从归档复用。
"""Freeze a same-environment review from existing selected skills, without inference."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from repro.artifacts.model_identity import capture_model_identity
from repro.artifacts.provenance import environment_snapshot
from repro.config import PROJECT_ROOT, load_config, resolve_path
from repro.datasets.io import load_split
from repro.integration.qa_adapter import build_prompts

_GPU_QUERY = "index,uuid,name,memory.total,driver_version,mig.mode.current"
_EXPECTED = {
    (1, "original"): "7b0504f244158cacabe5b858d477975aeb35f152044cf538d88d38b9805988b3",
    (1, "improved"): "0b1f5798886e6c98467e2f0f05dbc9ba3186fc374f95fef485c4e97a5dd763fa",
    (2, "original"): "6ffb4187bdbde0a3dc7b3d6b8226c33c67400c0bcd27ab80105924788346ec61",
    (2, "improved"): "b1185655e76e0d0677bffe6fc5721282bc5daf37e28328d555fb5228505a5165",
}


def _hash(path):
    # 接收文件路径，按原始字节计算并返回 SHA-256。
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    # 接收 JSON 文件路径，返回按 UTF-8 读取的解析内容。
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require(condition, message):
    # 接收条件和错误说明，校验失败时抛出异常，否则直接返回。
    if not condition:
        raise ValueError(message)


def _write(path, value):
    # 接收路径与数据，以 UTF-8 写入可审查的 JSON。
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def decide_reuse(checks, missing_hardware):
    # 接收可比性检查和缺失的历史硬件字段，返回能否严格复用、失败项及决策依据。
    """Unknown hardware state cannot satisfy a strict comparison gate."""
    failures = [name for name, passed in checks.items() if not passed]
    return {
        "reuse_allowed": not failures and not missing_hardware,
        "status": "passed" if not failures and not missing_hardware else "not_proven",
        "checks": checks,
        "failed_checks": failures,
        "missing_historical_hardware": missing_hardware,
        "decision_basis": "environment and immutable inputs only; no outcome-based selection",
    }


def prepare_same_environment(config_path="config.yaml", *, accept_missing_historical_gpu=False):
    # 接收主配置路径和是否接受历史 GPU 缺项的标志，冻结对照题目与技能，核验历史复用条件。
    # 返回已写出计划、标识和核验收据的新批次目录。
    root = PROJECT_ROOT
    settings = load_config(config_path, presets=["exploration", "same-environment"])
    source_batch = next((root / "outputs/exploration/selector-heldout").glob("20261205*"))
    source_plan = _read(source_batch / "plan.json")
    source_freeze = _read(source_batch / "freeze.json")
    source_summary = _read(source_batch / "summary.json")
    _require(source_summary["status"] == "completed", "Cached A30 batch is incomplete")
    summary_by_name = {row["name"]: row for row in source_summary["runs"]}
    jobs_by_name = {row["name"]: row for row in source_plan["jobs"]}
    audit_path = root / "outputs/exploration/summary/development-audit/audit-results.json"
    development = _read(audit_path)
    research_path = root / "outputs/exploration/summary/research-summary/research-summary.json"
    research = _read(research_path)
    _require(development["status"] == "passed", "Development freeze audit did not pass")
    batch = resolve_path(settings["experiment"]["output_root"]) / datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    batch.mkdir(parents=True, exist_ok=False)
    (batch / "frozen/data").mkdir(parents=True)
    (batch / "frozen/skills").mkdir()
    source_files = {}

    def track(path):
        # 接收来源路径，记录本次首次看到的摘要，再读时检查内容未变，返回该摘要。
        path = Path(path).resolve()
        checksum = _hash(path)
        _require(str(path) not in source_files or source_files[str(path)] == checksum, "Source changed")
        source_files[str(path)] = checksum
        return checksum

    for path in (
        audit_path,
        research_path,
        source_batch / "plan.json",
        source_batch / "freeze.json",
        source_batch / "summary.json",
        source_batch / "server_command.json",
    ):
        track(path)
    for relative, expected in source_freeze["files_sha256"].items():
        _require(track(source_batch / relative) == expected, f"Cached freeze changed: {relative}")
    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "split_manifest.json"):
        payload = (source_batch / "frozen/data" / name).read_bytes()
        (batch / "frozen/data" / name).write_bytes(payload)
    frozen_data = batch / "frozen/data"
    manifest = _read(frozen_data / "split_manifest.json")
    _require(manifest == _read(root / "manifests/data-v1/searchqa.json"), "Fixed manifest differs")
    examples = load_split(frozen_data, "test", "searchqa")
    identifiers = [example.id for example in examples]
    _require(identifiers == source_freeze["test_ids"] and len(set(identifiers)) == 50, "Test IDs differ")
    for split in ("train", "val", "test"):
        _require(
            _hash(frozen_data / f"{split}.jsonl") == manifest["splits"][split]["sha256"],
            f"Fixed data bytes differ: {split}",
        )

    gpu_stdout = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={_GPU_QUERY}", "--format=csv,noheader,nounits"], text=True
    ).strip()
    hardware = {
        "query": _GPU_QUERY,
        "stdout": gpu_stdout,
        "environment": {name: os.environ.get(name) for name in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")},
    }
    _require("NVIDIA A30" in gpu_stdout, "Expected current A30, refusing a silent hardware substitution")
    current_environment = environment_snapshot(offline=False)
    setup = root / ".cache/setup/20261205T092712+0800"
    versions_path = setup / "installed-locked-versions.json"
    baseline_versions = _read(versions_path)
    track(versions_path)
    current_versions = {name: importlib.metadata.version(name) for name in baseline_versions["packages"]}
    package_mismatches = {
        name: {"old": entry["installed"], "current": current_versions[name]}
        for name, entry in baseline_versions["packages"].items()
        if entry["installed"] != current_versions[name]
    }
    archived_environment = _read(source_batch / "environment.json")
    track(source_batch / "environment.json")
    hardware_audit_path = root.parent / "maintenance/20261205T090807+0800/environment-audit.json"
    hardware_audit = _read(hardware_audit_path)
    track(hardware_audit_path)
    archived_gpu = hardware_audit["host"]["gpu"]
    prototype = jobs_by_name["seed-1-improved"]["config"]
    identity = capture_model_identity(prototype["model"], synthetic=False)
    old_identity = _read(source_batch / "model_identity.json")
    track(source_batch / "model_identity.json")
    _require(identity == old_identity, "Model assets/precision/device differ from frozen A30 experiment")
    _write(batch / "model_identity.json", identity)

    archived_source = _read(source_batch / "source.json")
    track(source_batch / "source.json")
    core_mismatches = []
    # 源码身份是逐文件字节指纹，注释也会影响指纹，复核历史结果应使用当时锁定的版本。
    for relative, checksum in archived_source["project_python_sha256"].items():
        path = root / relative
        actual = track(path)
        if actual != checksum:
            core_mismatches.append(relative)
    prompt_checks = []
    for seed in (1, 2):
        legacy = jobs_by_name[f"seed-{seed}-improved"]
        run = Path(summary_by_name[f"seed-{seed}-improved"]["path"])
        skill = Path(legacy["skill"]).read_text(encoding="utf-8")
        rows = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
        track(run / "predictions.jsonl")
        _require([row["id"] for row in rows] == identifiers, "Cached prediction order/IDs differ")
        finished = [
            json.loads(line)
            for line in (run / "calls.jsonl").read_text().splitlines()
            if json.loads(line)["event"] == "call_finished"
        ]
        track(run / "calls.jsonl")
        _require(len(finished) == 50, "Unexpected cached call count")
        requests = {item["metadata"]["sample_id"]: item["request"] for item in finished}
        mismatch_ids = []
        for example, row in zip(examples, rows, strict=True):
            messages = build_prompts(example, skill)
            model = legacy["config"]["model"]
            payload = {
                "model": model["name"],
                "messages": messages,
                "temperature": model["temperature"],
                "seed": seed,
                "top_p": model["top_p"],
                "top_k": model["top_k"],
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": model["enable_thinking"]},
                "max_completion_tokens": model["max_completion_tokens"],
            }
            if requests.get(example.id) != payload or (
                row["target_system_prompt"] != messages[0]["content"]
                or row["target_user_prompt"] != messages[1]["content"]
            ):
                mismatch_ids.append(example.id)
        prompt_checks.append({"seed": seed, "requests": 50, "mismatch_ids": mismatch_ids})

    checks = {
        "full_model_identity": identity == old_identity,
        "python_and_core_packages": current_environment == archived_environment,
        "all_108_locked_packages": not package_mismatches,
        "captured_execution_and_scorer_sources": not core_mismatches,
        "all_100_combined_prompts_and_generation_payloads": not any(x["mismatch_ids"] for x in prompt_checks),
        "same_fixed_50_ids_and_data_bytes": True,
        "gpu_name_memory_driver": all(value in gpu_stdout for value in ("NVIDIA A30", "24576", "610.57.04")),
    }
    missing = ["historical MIG mode", "historical CUDA_VISIBLE_DEVICES/device mapping", "historical GPU UUID"]
    # The old GPU audit contains name/memory/driver, but no MIG mode, UUID or environment mapping.
    receipt = decide_reuse(checks, missing)
    receipt.update(
        hardware_snapshot=hardware,
        historical_hardware_audit=archived_gpu,
        software_snapshot=current_environment,
        software_packages=current_versions,
        package_mismatches=package_mismatches,
        source_mismatches=core_mismatches,
        prompt_checks=prompt_checks,
        explanation="Missing historical GPU configuration prevents proving exact reuse comparability.",
    )
    receipt["strict_match_proven"] = receipt["reuse_allowed"]
    # 已知检查失败时拒绝复用，只有明确记录的历史硬件缺项可以进入有限复用分支。
    if not receipt["reuse_allowed"]:
        _require(not receipt["failed_checks"], "Known environment conditions do not match; cannot reuse")
        _require(
            accept_missing_historical_gpu, "Historical GPU metadata is incomplete; explicit reuse required"
        )
        receipt.update(
            reuse_allowed=True,
            status="passed_with_limitations",
            user_authorized_reuse_despite_missing_historical_gpu_metadata=True,
            user_instruction="Reuse archived A30 combined scores; run only new original evaluations.",
        )
    _write(batch / "reuse-receipt.json", receipt)
    jobs, compared, skill_records, reused = [], [], [], []
    for seed in (1, 2):
        for condition in ("original", "improved"):
            group = development["groups"][f"seed-{seed}-{condition}"]
            source_skill = Path(group["runs"]["evolution"]) / "upstream/best_skill.md"
            checksum = track(source_skill)
            _require(checksum == _EXPECTED[seed, condition], "Previously selected skill changed")
            _require(checksum == group["checks"]["selected_skill"]["sha256"], "Development selection changed")
            legacy_test = next(
                row
                for row in research["runs"]
                if row["panel"] == "selector-test" and row["seed"] == seed and row["condition"] == condition
            )
            evaluated_skill = root / legacy_test["source_run"] / "skills/evaluated.md"
            _require(track(evaluated_skill) == checksum, "Table 3 skill bytes disagree with development")
            skill_path = batch / f"frozen/skills/seed-{seed}-{condition}.md"
            skill_path.write_bytes(source_skill.read_bytes())
            config = deepcopy(jobs_by_name[f"seed-{seed}-improved"]["config"])
            config["experiment"].update(
                condition=condition,
                seed=seed,
                output_root=str(batch / f"runs/seed-{seed}-{condition}"),
                allow_test=True,
            )
            config["evolution"]["selector"] = condition
            config["data"].update(
                split_dir=str(frozen_data), manifest=str(frozen_data / "split_manifest.json")
            )
            item = {
                "name": f"seed-{seed}-{condition}",
                "seed": seed,
                "condition": condition,
                "skill": str(skill_path),
                "skill_sha256": checksum,
                "config": config,
            }
            if condition == "original":
                jobs.append(item)
            else:
                reused.append(
                    {
                        "seed": seed,
                        "condition": condition,
                        "skill_sha256": checksum,
                        "path": summary_by_name[f"seed-{seed}-improved"]["path"],
                    }
                )
            compared.append(
                {
                    "seed": seed,
                    "condition": condition,
                    "origin": "new" if condition == "original" else "reused",
                    "path": None
                    if condition == "original"
                    else summary_by_name[f"seed-{seed}-improved"]["path"],
                    "skill_sha256": checksum,
                }
            )
            skill_records.append(
                {
                    "seed": seed,
                    "condition": condition,
                    "report_label": "combined" if condition == "improved" else condition,
                    "selected_id": group["checks"]["selected_skill"]["selected_id"],
                    "source_skill": str(source_skill),
                    "sha256": checksum,
                    "selection_evidence": "existing validation-selected skill, frozen before this review",
                }
            )
    lexical = source_batch / "frozen/skills/seed-2-lexical_only.md"
    _require(
        (batch / "frozen/skills/seed-2-original.md").read_bytes() == lexical.read_bytes(),
        "Seed 2 same-skill control is no longer byte-identical",
    )
    _write(
        batch / "protocol.json",
        {
            "title": "Same-environment review on the fixed 50 SearchQA questions",
            "primary_metric": "EM",
            "secondary_metric": "answer token F1",
            "conditions": ["original", "combined (code name: improved)"],
            "seeds": [1, 2],
            "base_qa_calls": 100,
            "max_http_attempts_per_question": 2,
            "optimization_allowed": False,
            "test_used_for_new_skill_or_hyperparameter_selection": False,
            "new_id_generalization_experiment": False,
            "bootstrap": {"unit": "unique question ID carrying both seeds", "resamples": 5000, "seed": 4051},
            "reused_historical_200_note": (
                "coverage-only vs original only; not evidence for combined generalization"
            ),
            "skill_records": skill_records,
            "seed2_original_equals_archived_lexical_only": True,
        },
    )
    for relative in (
        "src/repro/experiments/same_environment.py",
        "src/repro/experiments/same_environment_plan.py",
        "src/repro/evaluation/same_environment.py",
        "scripts/run_same_environment.py",
        "scripts/prepare_same_environment.py",
    ):
        path = root / relative
        if path.is_file():
            track(path)
    files = {
        path.relative_to(batch).as_posix(): _hash(path) for path in sorted(batch.rglob("*")) if path.is_file()
    }
    plan = {
        "schema_version": 1,
        "mode": "reuse_combined_100",
        "base_qa_calls": 100,
        "max_http_calls": 200,
        "purpose": "fixed_50_same_environment_review",
        "seeds": [1, 2],
        "test_ids": identifiers,
        "primary_metric": "EM",
        "optimization_allowed": False,
        "test_feedback_to_method_development_allowed": False,
        "source_batch": str(source_batch),
        "jobs": jobs,
        "reused_runs": reused,
        "compared_runs": compared,
        "model_identity": identity,
        "scorer_sha256": _hash(root / "src/repro/evaluation/metrics.py"),
        "source_files_sha256": source_files,
        "files_sha256": files,
        "reuse_receipt": receipt,
        "hardware_snapshot": hardware,
        "software_snapshot": current_environment,
        "software_packages": current_versions,
        "server_command_reference": _read(source_batch / "server_command.json"),
        "bootstrap_resamples": 5000,
        "bootstrap_seed": 4051,
    }
    _write(batch / "plan.json", plan)
    return batch
