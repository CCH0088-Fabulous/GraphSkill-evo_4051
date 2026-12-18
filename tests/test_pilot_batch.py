# 检验双数据集真实试跑的分区、全批次执行和状态汇报，包括失败时跳过无法复验的技能。
"""Pilot batch boundaries: both datasets, isolated outputs and no held-out examples."""

import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from repro.config import resolve_path
from repro.experiments.pilot import load_pilot_configs, run_pilots


@pytest.mark.parametrize(
    "rounds,allow_test,test_count,synthetic,valid",
    [
        (2, False, 0, False, True),
        (0, False, 0, False, False),
        (4, False, 0, False, False),
        (2, True, 0, False, False),
        (2, False, 1, False, False),
        (2, False, 0, True, False),
    ],
)
def test_pilot_round_override_preserves_real_data_and_test_boundaries(
    monkeypatch, rounds, allow_test, test_count, synthetic, valid
):
    # 组合轮数、合成标记及测试访问开关，断言只有符合真实试跑边界的配置通过。
    from repro.experiments import pilot

    def config(path, overrides):
        # 接收配置文件路径和覆盖项，以参数化的设置模拟返回两个数据集的试跑配置。
        dataset = Path(path).name.split(".")[0]
        return {
            "data": {"dataset": dataset, "split_dir": dataset},
            "model": {"backend": "transformers"},
            "evolution": {"generations": rounds},
            "experiment": {"allow_test": allow_test},
        }

    monkeypatch.setattr(pilot, "load_config", config)
    monkeypatch.setattr(pilot, "resolve_path", lambda path: path)
    monkeypatch.setattr(
        pilot,
        "verify_manifest",
        lambda path: {
            "dataset": path,
            "synthetic": synthetic,
            "splits": {"test": {"count": test_count}},
        },
    )
    if valid:
        assert set(load_pilot_configs()) == {"searchqa", "hotpotqa"}
    else:
        with pytest.raises(ValueError):
            load_pilot_configs()


@pytest.mark.parametrize("fail_searchqa", [False, True])
@pytest.mark.parametrize("relative_output", [False, True])
def test_pilot_runs_both_datasets_and_evaluates_only_completed_skills(
    tmp_path, monkeypatch, fail_searchqa, relative_output
):
    # 模拟成功和失败的两套进化，断言跑对任务并且仅在有完成技能时执行独立验证。
    from repro.experiments import pilot

    invocations = []

    def config(path, overrides=()):
        # 接收预设路径和覆盖设置，返回包含条件和目标目录的模拟试跑配置。
        dataset = Path(path).name.split(".")[0]
        result = {
            "data": {"dataset": dataset, "split_dir": dataset},
            "model": {"backend": "transformers", "temperature": 0.0},
            "evolution": {"generations": 1},
            "experiment": {
                "allow_test": False, "condition": "original", "output_root": "default-results",
            },
        }
        for override in overrides:
            field, value = override.split("=", 1)
            section, key = field.split(".")
            result[section][key] = yaml.safe_load(value)
        return result

    def manifest(path):
        # 依据临时分区路径返回数据集和分区数，用于模拟数据核验。
        return {"dataset": Path(path).name, "synthetic": False, "splits": {"test": {"count": 0}}}

    @contextmanager
    def server(_settings, _directory):
        # 接收配置与运行位置，以模拟服务上下文提供启动命令并记录退出。
        assert _settings["temperature"] == 0.6
        yield ["fake-server"]

    def write_run(cfg, skill=False):
        # 接收模拟配置和是否保存技能的标志，写出该子运行的摘要与可选技能并返回运行路径。
        root = Path(cfg["experiment"]["output_root"]) / "run"
        root.mkdir(parents=True)
        (root / "run_summary.json").write_text(json.dumps({"status": "completed", "usage": {"calls": 0}}))
        if skill:
            (root / "upstream").mkdir()
            (root / "upstream/best_skill.md").write_text("fake skill")
        return root

    def baseline(cfg, *, split, saved_skill=None):
        # 接收试跑配置、验证分区和可选技能，记录本次评估并返回模拟运行位置。
        assert split == "val" and not cfg["experiment"]["allow_test"]
        assert cfg["model"]["temperature"] == 0.6
        invocations.append((cfg["data"]["dataset"], cfg["experiment"]["condition"], bool(saved_skill)))
        return write_run(cfg)

    def evolution(cfg):
        # 接收进化配置，模拟进化成功保存技能或在指定数据集上失败。
        assert cfg["model"]["temperature"] == 0.6
        dataset = cfg["data"]["dataset"]
        invocations.append((dataset, "original", False))
        if dataset == "searchqa" and fail_searchqa:
            raise RuntimeError("fixture failure")
        return write_run(cfg, skill=True)

    monkeypatch.setattr(pilot, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(pilot, "load_config", config)
    monkeypatch.setattr(pilot, "verify_manifest", manifest)
    monkeypatch.setattr(pilot, "resolve_path", lambda path: resolve_path(path, root=tmp_path))
    monkeypatch.setattr(pilot, "managed_transformers_server", server)
    monkeypatch.setattr(pilot, "run_baseline", baseline)
    monkeypatch.setattr(pilot, "run_evolution_experiment", evolution)
    configured_root = "central-results" if relative_output else (tmp_path / "central-results").as_posix()
    working_directory = tmp_path / "elsewhere"
    working_directory.mkdir()
    monkeypatch.chdir(working_directory)
    report = run_pilots([
        "model.temperature=0.6", f"experiment.output_root={configured_root}",
    ])
    assert report.parent == tmp_path / "central-results/pilot-check"
    assert not (tmp_path / "outputs").exists()
    result = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    assert result["status"] == ("incomplete" if fail_searchqa else "completed")
    assert result["test_examples_used"] is False
    assert len(result["runs"]) == 8
    assert ("hotpotqa", "original", True) in invocations
    assert (("searchqa", "original", True) in invocations) is not fail_searchqa
    if fail_searchqa:
        assert [row["status"] for row in result["runs"] if row["dataset"] == "searchqa"] == [
            "completed",
            "completed",
            "failed",
            "skipped",
        ]


@pytest.mark.parametrize("status,expected", [("completed", 0), ("incomplete", 1)])
def test_pilot_cli_reports_incomplete_batch_as_failure(tmp_path, monkeypatch, status, expected):
    # 按参数模拟运行器写出的批次状态，断言命令对应返回成功或失败的退出码。
    from scripts import run_pilots as entrypoint

    (tmp_path / "summary.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    monkeypatch.setattr(entrypoint, "run_pilots", lambda overrides: tmp_path)
    assert entrypoint.main([]) == expected
