# 检验正式开发批次的配置快照、按种子执行、选定技能复验和测试分区隔离。
"""Formal comparisons snapshot settings, preserve failures, and never infer on test."""

import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pytest

from repro.config import load_config
from repro.experiments import formal


@pytest.mark.parametrize("failure", [False, True])
def test_formal_batch_uses_snapshot_and_skips_selection_after_failure(tmp_path, monkeypatch, failure):
    # 用临时目录和失败情形运行批次，检查保存配置与完整状态，确认失败后不会误评选定技能。
    configs = {
        name: load_config("config.yaml", presets=["course", f"{name}.course"])
        for name in formal.DATASETS
    }
    for config in configs.values():
        config["experiment"]["output_root"] = str(tmp_path)
    originals = deepcopy(configs)
    calls = []
    monkeypatch.setattr(formal, "load_formal_configs", lambda path, overrides, **kwargs: configs)
    monkeypatch.setattr(formal, "environment_snapshot", lambda **kwargs: {})
    monkeypatch.setattr(formal, "source_snapshot", lambda: {})

    @contextmanager
    def server(settings, directory):
        # 接收模型设置和服务日志目录，提供该测试的模拟服务启动命令。
        yield ["fixture-server"]

    def execute(config, *, split="val", saved_skill=None):
        # 接收运行配置、分区与技能，构造成功或失败的子运行，返回临时运行目录。
        assert split == "val" and not config["experiment"]["allow_test"]
        name = config["data"]["dataset"]
        condition = config["experiment"]["condition"]
        calls.append((name, condition, saved_skill is not None))
        assert config["evolution"]["generations"] == 3
        if failure and name == "searchqa" and condition == "original" and saved_skill is None:
            raise RuntimeError("fixture evolution failure")
        run = Path(config["experiment"]["output_root"]) / "run"
        run.mkdir(parents=True)
        (run / "run_summary.json").write_text(json.dumps({"status": "completed", "usage": {"calls": 0}}))
        if condition == "original" and saved_skill is None:
            (run / "upstream").mkdir()
            (run / "upstream/best_skill.md").write_text("fixture selected skill")
        config["evolution"]["generations"] = 99
        return run

    monkeypatch.setattr(formal, "managed_transformers_server", server)
    monkeypatch.setattr(formal, "run_baseline", execute)
    monkeypatch.setattr(formal, "run_evolution_experiment", execute)
    report = formal.run_formal()
    result = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    assert result["status"] == ("incomplete" if failure else "completed")
    assert result["test_examples_sent_to_model"] is False
    assert result["temporary_server_stopped"] is True
    assert len(result["runs"]) == 8
    assert ("hotpotqa", "original", True) in calls
    assert (("searchqa", "original", True) in calls) is not failure
    assert configs == originals
    assert json.loads((report / "config.json").read_text(encoding="utf-8")) == originals


def test_formal_preflight_rejects_test_enabled_before_starting_server(monkeypatch):
    # 把测试访问打开后尝试正式开发，断言在启动模型服务之前拒绝。
    config = load_config("config.yaml", presets=["course", "searchqa.course"])
    config["experiment"]["allow_test"] = True
    monkeypatch.setattr(formal, "load_config", lambda *args, **kwargs: deepcopy(config))
    with pytest.raises(ValueError, match="test disabled"):
        formal.load_formal_configs("config.yaml")


@pytest.mark.parametrize("invalid", [None, "test_enabled", "wrong_size"])
def test_searchqa_only_preflight_preserves_course_sizes_and_test_boundary(monkeypatch, invalid):
    # 构造参数指定的正常或异常设置，验证 SearchQA 独立开发仍检查课程规模且关停测试访问。
    config = load_config("config.yaml", presets=["course", "searchqa.course"])
    manifest = {"dataset": "searchqa", "synthetic": False,
                "splits": {name: {"count": n} for name, n in (("train", 100), ("val", 30), ("test", 50))}}
    if invalid == "test_enabled":
        config["experiment"]["allow_test"] = True
    if invalid == "wrong_size":
        manifest["splits"]["test"]["count"] = 1000
    requested = []

    def configuration(path, overrides, *, presets):
        # 接收配置路径、覆盖与预设，返回可注入错误的模拟课程配置。
        requested.append(presets)
        return deepcopy(config)

    monkeypatch.setattr(formal, "load_config", configuration)
    monkeypatch.setattr(formal, "verify_manifest", lambda *args: manifest)
    monkeypatch.setattr(formal, "verify_manifest_reference", lambda *args: None)
    if invalid:
        with pytest.raises(ValueError):
            formal.load_formal_configs("config.yaml", datasets=("searchqa",))
    else:
        assert formal.load_formal_configs("config.yaml", datasets=("searchqa",)) == {"searchqa": config}
    assert requested == [["course", "searchqa.course"]]


def test_searchqa_cli_dispatches_requested_seeds_without_hotpotqa(tmp_path, monkeypatch):
    # 从命令行指定 SearchQA 和种子，核对只分派所请求的数据集与种子。
    from scripts import run_formal

    report = tmp_path / "report"
    report.mkdir()
    (report / "summary.json").write_text(json.dumps({"status": "completed"}))
    captured = []

    def run(path, overrides, *, datasets, seeds):
        # 接收入口传来的实验配置和种子，记录实际分派参数并返回模拟批次位置。
        captured.append((path, overrides, datasets, seeds))
        return report

    monkeypatch.setattr(run_formal, "run_formal", run)
    assert run_formal.main(["--dataset", "searchqa", "--seeds", "0", "42", "127"]) == 0
    assert captured == [("config.yaml", [], ("searchqa",), [0, 42, 127])]


def test_searchqa_cli_rejects_mixed_protocols():
    # 同时传入互斥的开发协议选项，断言 CLI 拒绝歧义。
    from scripts import run_formal

    with pytest.raises(SystemExit) as exc:
        run_formal.main(["--dataset", "searchqa", "--provisional-hotpotqa"])
    assert exc.value.code == 2
