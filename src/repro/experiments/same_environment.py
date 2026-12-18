# 预检并执行固定 50 题的对照计划。执行前确认题目、模型和技能身份，运行时仅评估登记的冻结技能。
"""Run only preregistered frozen SearchQA same-environment evaluations."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from repro.artifacts.fingerprints import file_sha256
from repro.artifacts.model_identity import capture_model_identity
from repro.artifacts.provenance import environment_snapshot, source_snapshot
from repro.config import validate_config
from repro.datasets.manifests import verify_manifest
from repro.experiments.baselines import run_baseline
from repro.serving.lifecycle import managed_transformers_server

_IDENTITY_FIELDS = ("fingerprint_sha256", "precision", "attention_implementation", "device")


def _read(path: Path) -> Any:
    # 接收 JSON 路径，读出并返回解析后的记录。
    return json.loads(path.read_text(encoding="utf-8"))


def _require(condition: bool, message: str) -> None:
    # 接收检查结果及错误说明，失败时抛出异常，通过时直接结束。
    if not condition:
        raise ValueError(message)


def _path(value: str, batch: Path) -> Path:
    # 接收记录路径和批次根目录，相对路径以批次目录为基准，返回解析后的绝对路径。
    path = Path(value)
    return (path if path.is_absolute() else batch / path).resolve()


def _verify_files(plan: dict, batch: Path) -> None:
    # 接收冻结计划与批次目录，逐一核验冻结副本、来源文件和各自的指纹，无返回值。
    frozen = plan["files_sha256"]
    _require(bool(frozen), "A nonempty frozen-file checksum map is required")
    for relative, checksum in frozen.items():
        path = (batch / relative).resolve()
        _require(path.is_relative_to(batch), "Frozen file escapes its batch")
        _require(file_sha256(path) == checksum, f"Frozen input changed: {relative}")
    evidence = plan["source_files_sha256"]
    _require(bool(evidence), "Recorded source checksums are required")
    for filename, checksum in evidence.items():
        path = Path(filename)
        _require(path.is_absolute(), "Source evidence paths must be absolute")
        _require(file_sha256(path) == checksum, f"Source evidence changed: {filename}")



def capture_hardware(query: str) -> dict:
    # 接收 GPU 查询字段，采集 nvidia-smi 输出及运行映射，返回本次可核对的设备信息。
    """Capture static device/driver configuration, excluding utilization."""
    completed = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True, timeout=10,
    )
    return {
        "query": query, "stdout": completed.stdout.strip(),
        "environment": {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")},
    }


def _verify_runtime(plan: dict) -> None:
    # 接收冻结计划，核对当前设备环境和软件版本，失败时抛出异常。
    expected = plan["hardware_snapshot"]
    _require(capture_hardware(expected["query"]) == expected, "GPU configuration changed since preflight")
    _require(environment_snapshot(offline=False) == plan["software_snapshot"],
             "Software environment changed since preflight")
    for package, expected_version in plan.get("software_packages", {}).items():
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = None
        _require(version == expected_version, f"Software package changed: {package}")


def validate_plan(plan_path: Path) -> dict:
    # 接收计划文件路径，核验冻结输入、应评估的方法和种子及当前模型身份。
    # 校验通过返回计划，预检本身只读本机的已有设置和证据。
    """Check existing files and model identity; never start a model service."""
    plan_path = Path(plan_path).resolve()
    batch = plan_path.parent
    plan = _read(plan_path)
    _verify_files(plan, batch)
    _verify_runtime(plan)
    identifiers = plan["test_ids"]
    _require(len(identifiers) == len(set(identifiers)) == 50, "Exactly 50 frozen test IDs required")
    jobs = plan["jobs"]
    reused = plan.get("reused_runs", [])
    expected = {(seed, condition) for seed in (1, 2) for condition in ("original", "improved")}
    actual = {(job["seed"], job["condition"]) for job in jobs}
    _require(len(actual) == len(jobs), "Duplicate new evaluation jobs")
    # 复用模式要求两份改进结果都有记录，新增任务只评两个种子的原方法。
    if reused:
        _require(len(reused) == 2, "Reuse must cover both preregistered combined runs")
        reused_keys = {(item["seed"], item["condition"]) for item in reused}
        _require(reused_keys == {(1, "improved"), (2, "improved")}, "Only combined runs may be reused")
        receipt = plan["reuse_receipt"]
        strict = receipt.get("status") == "passed" and receipt.get("strict_match_proven") is not False
        authorized_limitation = (
            receipt.get("status") == "passed_with_limitations"
            and receipt.get("user_authorized_reuse_despite_missing_historical_gpu_metadata") is True
            and receipt.get("strict_match_proven") is False
            and bool(receipt.get("missing_historical_hardware"))
        )
        _require(receipt.get("reuse_allowed") is True and (strict or authorized_limitation),
                 "Existing A30 reuse lacks strict proof or the explicit limited-reuse authorization")
        _require(all(value is True for value in receipt.get("checks", {}).values()),
                 "The reuse receipt records a hard mismatch or an unverified non-hardware check")
        _require(actual == {(1, "original"), (2, "original")}, "Reuse mode requires two original jobs")
        for item in reused:
            path = _path(item["path"], batch)
            _require(path.is_dir(), "Missing reused evaluation directory")
            _require(_read(path / "run_summary.json")["status"] == "completed", "Incomplete reused run")
            _require(file_sha256(path / "skills/evaluated.md") == item["skill_sha256"],
                     "Reused skill differs from its locked comparison object")
    else:
        _require(actual == expected, "Non-reuse mode requires both methods and seeds")
    expected_model, expected_budget, expected_manifest = None, None, None
    output_paths = set()
    _require(len({job["name"] for job in jobs}) == len(jobs), "Duplicate job names")
    for job in jobs:
        config = job["config"]
        validate_config(config)
        _require(config["data"]["dataset"] == "searchqa", "Only frozen SearchQA is allowed")
        _require(config["model"]["backend"] == "transformers", "Local Transformers backend is required")
        _require(config["experiment"]["allow_test"] is True, "The frozen evaluation must allow test")
        _require(config["experiment"]["seed"] == job["seed"], "Job seed differs from its frozen config")
        _require(config["experiment"]["condition"] == job["condition"], "Job condition differs")
        _require(config["evolution"]["selector"] == job["condition"], "Wrong evaluation selector label")
        _require(config["experiment"]["profile"] != "synthetic", "Synthetic evaluation is forbidden")
        root = _path(config["data"]["split_dir"], batch)
        _require(root.is_relative_to(batch), "Evaluation data must be a frozen batch copy")
        manifest = verify_manifest(root)
        _require(not manifest.get("synthetic") and manifest["dataset"] == "searchqa",
                 "Real SearchQA required")
        _require(manifest["splits"]["test"]["ids"] == identifiers, "Frozen test ID order differs")
        if expected_manifest is None:
            expected_manifest = manifest
        _require(manifest == expected_manifest, "New jobs use different frozen data manifests")
        _require({key: value["count"] for key, value in manifest["splits"].items()}
                 == {"train": 100, "val": 30, "test": 50}, "Wrong frozen partition sizes")
        skill = _path(job["skill"], batch)
        _require(skill.is_relative_to(batch), "New evaluations must use a frozen batch skill copy")
        _require(file_sha256(skill) == job["skill_sha256"], "Frozen skill hash differs")
        _require(plan["files_sha256"].get(skill.relative_to(batch).as_posix()) == job["skill_sha256"],
                 "Skill is absent from the frozen-file receipt")
        output = _path(config["experiment"]["output_root"], batch)
        _require(output.is_relative_to(batch / "runs"), "Evaluation outputs must stay under this batch/runs")
        _require(not output.exists(), "Refusing to reuse a previous job output directory")
        _require(output not in output_paths, "New jobs must have distinct output roots")
        output_paths.add(output)
        if expected_model is None:
            expected_model, expected_budget = config["model"], config["budget"]
        _require(config["model"] == expected_model, "New jobs differ in model/decoder settings")
        _require(config["budget"] == expected_budget, "New jobs differ in call/generation limits")
        retries = config["model"]["max_retries"]
        _require(retries <= 1, "This review permits at most one HTTP retry per question")
    current = capture_model_identity(expected_model, synthetic=False)
    _require(bool(current.get("fingerprint_sha256")), "A complete local model fingerprint is required")
    _require(all(current.get(key) == plan["model_identity"].get(key) for key in _IDENTITY_FIELDS),
             "Current model fingerprint or inference mode differs from the frozen preflight")
    return plan


def _save(path: Path, value: Any) -> None:
    # 接收目标路径和可序列化数据，先写临时 JSON 再替换目标，避免读到半写入的状态。
    temporary = path.with_suffix(path.suffix + ".pending")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def _event(batch: Path, event: str, **details: Any) -> None:
    # 接收批次目录、事件名和附加信息，向事件文件补写一行带时间戳的记录。
    record = {"timestamp": datetime.now(UTC).isoformat(), "event": event, **details}
    with (batch / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def _verify_result(path: Path, job: dict, plan: dict) -> dict:
    # 接收一次运行路径、任务和计划，检查固定题、技能、模型和重试边界，返回验证后的摘要。
    summary = _read(path / "run_summary.json")
    _require(summary["status"] in {"completed", "completed_with_errors"}, "QA evaluation did not finish")
    _require(summary["n"] == 50 and summary["dataset"] == "searchqa" and summary["split"] == "test",
             "Evaluation has the wrong scope")
    rows = [json.loads(line) for line in (path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    ids = [row["id"] for row in rows]
    _require(len(ids) == len(set(ids)) == 50 and set(ids) == set(plan["test_ids"]),
             "Predictions do not cover the frozen 50 questions exactly")
    _require(all(row["condition"] == job["condition"] and row["split"] == "test"
                 and row["skill_id"] == job["skill_sha256"] for row in rows),
             "Predictions used the wrong frozen condition or skill")
    _require(file_sha256(path / "skills/evaluated.md") == job["skill_sha256"], "Evaluated skill changed")
    model = _read(path / "model_identity.json")
    _require(all(model.get(key) == plan["model_identity"].get(key) for key in _IDENTITY_FIELDS),
             "Evaluated model differs from the frozen identity")
    manifest = _read(path / "data_manifest.json")
    _require(manifest["splits"]["test"]["ids"] == plan["test_ids"], "Evaluated test IDs changed")
    calls = summary["usage"]["calls"]
    # 对单任务核查总调用下限及含重试的上限，区分 50 道题与可能更多的请求。
    maximum = 50 * (job["config"]["model"]["max_retries"] + 1)
    _require(50 <= calls <= maximum, "Metered QA calls exceed the explicit per-question retry bound")
    return summary


def execute_plan(plan_path: Path) -> Path:
    # 接收冻结计划路径，使用一份模型服务按任务评估并记录停止及失败状态，返回批次目录。
    """Run two original jobs or all four jobs; failures never trigger another run."""
    plan_path = Path(plan_path).resolve()
    batch = plan_path.parent
    _require(not (batch / "summary.json").exists(), "Refusing to restart a previously launched batch")
    raw = _read(plan_path)
    started = time.monotonic()
    summary = {
        "status": "running", "purpose": "fixed_50_same_environment_review",
        "dataset": "searchqa", "split": "test", "seeds": [1, 2], "conditions": ["original", "improved"],
        "new_base_qa_calls": 50 * len(raw["jobs"]), "runs": [], "reused_runs": raw.get("reused_runs", []),
        "optimization_allowed": False, "test_feedback_to_method_development_allowed": False,
        "runner_pid": os.getpid(), "temporary_server_stopped": None, "error": None,
        "reuse_status": raw.get("reuse_receipt", {}).get("status"),
        "strict_match_proven": raw.get("reuse_receipt", {}).get("strict_match_proven"),
        "missing_historical_hardware": raw.get("reuse_receipt", {}).get("missing_historical_hardware", []),
        "user_authorized_reuse_despite_missing_historical_gpu_metadata": raw.get("reuse_receipt", {}).get(
            "user_authorized_reuse_despite_missing_historical_gpu_metadata", False
        ),
    }
    _save(batch / "summary.json", summary)
    _event(batch, "batch_started", runner_pid=os.getpid())
    try:
        plan = validate_plan(plan_path)
        _save(batch / "environment.json", environment_snapshot(offline=False))
        _save(batch / "source.json", source_snapshot())
        jobs = plan["jobs"]
        summary["maximum_new_requests_including_http_retries"] = sum(
            50 * (job["config"]["model"]["max_retries"] + 1) for job in jobs
        )
        with managed_transformers_server(jobs[0]["config"]["model"], batch / "server") as command:
            _save(batch / "server_command.json", {"argv": command})
            for job in jobs:
                result = {key: job[key] for key in ("name", "seed", "condition", "skill_sha256")}
                try:
                    _verify_files(plan, batch)
                    _verify_runtime(plan)
                    _event(batch, "evaluation_started", **result)
                    path = run_baseline(
                        deepcopy(job["config"]), split="test", saved_skill=_path(job["skill"], batch)
                    )
                    recorded = _verify_result(path, job, plan)
                    _verify_files(plan, batch)
                    _verify_runtime(plan)
                    result.update(path=str(path), status=recorded["status"], summary=recorded)
                except Exception as exc:
                    result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    matches = sorted(_path(job["config"]["experiment"]["output_root"], batch).glob(
                        "*/run_summary.json"
                    ))
                    if matches:
                        result["path"] = str(matches[-1].parent)
                        result["summary"] = _read(matches[-1])
                    summary["error"] = result["error"]
                summary["runs"].append(result)
                _event(batch, "evaluation_finished", **result)
                summary["elapsed_s"] = time.monotonic() - started
                _save(batch / "summary.json", summary)
                if summary["error"]:
                    break
        summary["temporary_server_stopped"] = True
        _verify_files(plan, batch)
        _verify_runtime(plan)
        complete = len(summary["runs"]) == len(jobs) and not summary["error"]
        warnings = any(row["status"] == "completed_with_errors" for row in summary["runs"])
        status = "completed_with_errors" if warnings else "completed"
        summary["status"] = status if complete else "incomplete"
    except Exception as exc:
        summary.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        _event(batch, "batch_error", error=summary["error"])
    finally:
        summary["elapsed_s"] = time.monotonic() - started
        counts = [row.get("summary", {}).get("usage", {}).get("calls") for row in summary["runs"]]
        known = [value for value in counts if isinstance(value, int)]
        summary["known_new_actual_metered_calls"] = sum(known)
        summary["new_actual_metered_calls"] = sum(known) if len(known) == len(counts) else None
        summary["runs_with_unavailable_call_count"] = len(counts) - len(known)
        _save(batch / "summary.json", summary)
        _event(batch, "batch_finished", status=summary["status"], error=summary["error"])
    return batch
