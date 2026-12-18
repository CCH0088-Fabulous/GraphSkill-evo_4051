# 编排 B/C 独立真实数据试跑。两个数据集各执行四个子运行，共用一次模型服务，结果用于检查流程和证据是否完整。
"""Run the two frozen pilot datasets with one local model service."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from repro.artifacts.store import RunStore
from repro.config import PROJECT_ROOT, load_config, resolve_path
from repro.datasets.manifests import verify_manifest
from repro.experiments.baselines import run_baseline
from repro.experiments.evolution import run_evolution_experiment
from repro.serving.lifecycle import managed_transformers_server

_DATASETS = ("searchqa", "hotpotqa")
_CONDITIONS = ("no_skill", "initial_skill", "original", "selected_val")


def load_pilot_configs(overrides: list[str] | None = None) -> dict[str, dict[str, Any]]:
    # 接收可选命令行覆盖，核对两套真实分区及共享模型和测试禁用状态，返回两个数据集的配置。
    """Reject mismatched models, data boundaries or accidental test use before starting."""
    configs = {
        name: load_config(PROJECT_ROOT / f"configs/{name}.pilot.yaml", overrides or [])
        for name in _DATASETS
    }
    shared_model = configs[_DATASETS[0]]["model"]
    for name, config in configs.items():
        manifest = verify_manifest(resolve_path(config["data"]["split_dir"]))
        if manifest["dataset"] != name or config["data"]["dataset"] != name:
            raise ValueError(f"Dataset mismatch for {name}")
        if manifest.get("synthetic") or manifest["splits"]["test"]["count"]:
            raise ValueError(f"{name} pilot must contain real data and no test examples")
        if config["experiment"]["allow_test"] or not 1 <= config["evolution"]["generations"] <= 3:
            raise ValueError("Pilot requires test disabled and one to three evolution rounds")
        if config["model"] != shared_model or shared_model["backend"] != "transformers":
            raise ValueError("Both pilots must use the same configured Transformers model")
    return configs


def run_pilots(overrides: list[str] | None = None) -> Path:
    # 接收可选覆盖，启动一次模型服务并依次运行八个子任务，写出验收范围、状态和账本，返回批次目录。
    configs = load_pilot_configs(overrides)
    report = RunStore(resolve_path(configs[_DATASETS[0]]["experiment"]["output_root"]) / "pilot-check")
    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    server_stopped = False
    error = None
    report.save_json(
        "scope.json",
        {
            "purpose": "real_data_pilot",
            "research_results": False,
            "test_examples_used": False,
            "datasets": list(_DATASETS),
            "conditions": list(_CONDITIONS),
            "profile": "pilot",
        },
    )
    print(f"Pilot report: {report.path}", flush=True)
    try:
        with managed_transformers_server(configs[_DATASETS[0]]["model"], report.path / "server") as argv:
            report.save_json("server_command.json", {"argv": argv})
            for dataset in _DATASETS:
                best_skill: Path | None = None
                for condition in _CONDITIONS:
                    if condition == "selected_val" and best_skill is None:
                        results.append(
                            {
                                "dataset": dataset,
                                "condition": condition,
                                "status": "skipped",
                                "error": "Original evolution did not produce a final skill",
                            }
                        )
                        continue
                    # 目录名区分独立复验，评估时使用的仍是已选原方法技能及其条件标签。
                    selected_condition = "original" if condition == "selected_val" else condition
                    output_root = report.path / "runs" / dataset / condition
                    config = load_config(
                        PROJECT_ROOT / f"configs/{dataset}.pilot.yaml",
                        [
                            *(overrides or []),
                            f"experiment.condition={selected_condition}",
                            f"experiment.output_root={output_root.as_posix()}",
                        ],
                    )
                    report.record_event("pilot_run_started", dataset=dataset, condition=condition)
                    print(f"Starting {dataset}/{condition}", flush=True)
                    try:
                        if condition == "original":
                            # 进化任务产生最终技能，其他任务直接在验证集上用指定条件答题。
                            path = run_evolution_experiment(config)
                        else:
                            path = run_baseline(
                                config,
                                split="val",
                                saved_skill=best_skill if condition == "selected_val" else None,
                            )
                        summary = json.loads((path / "run_summary.json").read_text(encoding="utf-8"))
                        if condition == "original":
                            candidate = path / "upstream/best_skill.md"
                            if summary["status"] == "completed" and candidate.is_file():
                                best_skill = candidate
                        result = {
                            "dataset": dataset,
                            "condition": condition,
                            "path": str(path),
                            "status": summary["status"],
                            "error": summary.get("error"),
                            "usage": summary["usage"],
                        }
                        if condition == "original" and best_skill is None:
                            result.update(
                                status="failed", error="Evolution did not save a completed final skill"
                            )
                    except Exception as exc:
                        candidates = (
                            sorted(output_root.glob("*/run_summary.json")) if output_root.exists() else []
                        )
                        result = {
                            "dataset": dataset,
                            "condition": condition,
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                            "path": str(candidates[-1].parent) if candidates else None,
                        }
                    results.append(result)
                    report.record_event("pilot_run_finished", **result)
                    print(
                        f"Finished {dataset}/{condition}: {result['status']} {result.get('path')}", flush=True
                    )
        server_stopped = True
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        status = (
            "completed"
            if len(results) == len(_DATASETS) * len(_CONDITIONS)
            and all(result["status"] == "completed" for result in results)
            and server_stopped
            else "incomplete"
        )
        report.save_json(
            "summary.json",
            {
                "status": status,
                "purpose": "real_data_pilot",
                "research_results": False,
                "test_examples_used": False,
                "temporary_server_stopped": server_stopped,
                "elapsed_s": time.perf_counter() - started,
                "runs": results,
                "error": error,
            },
        )
        print(f"Pilot report: {report.path} ({status})", flush=True)
    return report.path
