# 检验数据命令采用共享配置和显式覆盖，并保证 pilot 只读父分区的训练与验证数据。
"""Dataset entry points use the shared settings without exposing held-out data to pilots."""

import sys
from pathlib import Path

import pytest
import yaml

from repro.config import PROJECT_ROOT


@pytest.mark.parametrize("dataset", ["searchqa", "hotpotqa"])
@pytest.mark.parametrize("mode", ["parquet", "viewer"])
def test_preparation_entrypoints_use_config_and_cli_overrides(tmp_path, monkeypatch, dataset, mode):
    # 对指定数据集和下载模式运行命令替身，核对规模、版本、缓存和输出是否按配置传递。
    from scripts import prepare_hotpotqa, prepare_searchqa

    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    config["preparation"].update(
        raw_cache_dir=str(tmp_path / "cache"), seed=7, train_count=8, val_count=4, test_count=2
    )
    config["preparation"][f"{dataset}_revision"] = "a" * 40
    config["preparation"][f"{dataset}_download_mode"] = mode
    output = tmp_path / f"{dataset}-data"
    config["presets"][f"{dataset}.course"]["data"]["split_dir"] = str(output)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    captured = {}

    def result(sizes):
        # 接收模拟分区规模，返回供入口脚本读取和打印的简化清单。
        return {"splits": {key: {"count": value} for key, value in sizes.items()}, "source": {}}

    if dataset == "searchqa":
        def prepare(raw, manifest_dir, target, sizes, **options):
            # 接收 SearchQA 来源、标识清单和输出等参数，保存调用记录并返回模拟结果。
            captured.update(raw=raw, target=target, sizes=sizes, options=options)
            return result(sizes)

        monkeypatch.setattr(prepare_searchqa, "prepare_searchqa", prepare)
        main = prepare_searchqa.main
    else:
        def prepare(target, sizes, **options):
            # 接收公开 HotpotQA 准备参数，保存调用记录并返回模拟结果。
            captured.update(target=target, sizes=sizes, options=options)
            return result(sizes)

        monkeypatch.setattr(prepare_hotpotqa, "prepare_public_hotpotqa", prepare)
        main = prepare_hotpotqa.main
    monkeypatch.setattr(sys, "argv", ["prepare", "--config", str(config_path), "--train", "3"])
    main()
    assert captured["target"] == output
    assert captured["sizes"] == {"train": 3, "val": 4, "test": 2}
    assert captured["options"]["seed"] == 7
    assert captured["options"]["hf_revision"] == ("a" * 40 if mode == "parquet" else None)
    assert captured["options"]["download_mode"] == mode
    assert captured["options"]["cache_dir"] == tmp_path / "cache"


def test_hotpot_course_source_uses_configured_local_paths(tmp_path, monkeypatch):
    # 构造临时配置指向各课程分区，断言入口不走公开数据源，直接传递配置中的本地路径。
    from scripts import prepare_hotpotqa

    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    config["preparation"]["hotpotqa_source"] = "course"
    for split in ("train", "val", "test"):
        config["preparation"][f"hotpotqa_raw_{split}"] = str(tmp_path / f"{split}.json")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    captured = {}

    def prepare(paths, output, sizes, **kwargs):
        # 接收候选分区路径及规模，记录实参并返回用于命令验证的模拟清单。
        captured.update(paths=paths, sizes=sizes)
        return {"splits": {key: {"count": value} for key, value in sizes.items()}, "source": {}}

    monkeypatch.setattr(prepare_hotpotqa, "prepare_hotpotqa", prepare)
    monkeypatch.setattr(sys, "argv", ["prepare", "--config", str(path)])
    prepare_hotpotqa.main()
    assert captured["paths"] == {split: tmp_path / f"{split}.json" for split in ("train", "val", "test")}


def test_pilot_preparation_reads_only_training_and_validation(tmp_path, monkeypatch):
    # 模拟加载和冻结流程，检查两个 pilot 只读取训练与验证且生成的测试分区为空。
    from scripts import make_pilot_data

    reads = []
    generated = []
    settings = {"pilot_train_count": 3, "pilot_val_count": 2, "pilot_seed": 17}

    def config(_path, *, presets):
        # 接收预设名，解析其中的数据集和运行配置名，返回相应的临时路径及抽样设置。
        dataset, profile = presets[-1].split(".")
        return {
            "data": {"split_dir": str(tmp_path / profile / dataset), "manifest": None},
            "preparation": settings,
        }

    def manifest(path):
        # 接收临时目录路径，以目录名模拟数据集身份，返回简化的分区来源清单。
        return {"dataset": Path(path).name, "source": {}}

    def read_split(_parent, split, dataset):
        # 接收父目录、分区和数据集，记录读取范围并返回空的模拟记录列表。
        reads.append((dataset, split))
        return []

    def freeze(dataset, by_split, output, sizes, **kwargs):
        # 接收待冻结分区和抽样设置，记录命令交给冻结函数的内容，无需实际写入。
        generated.append((dataset, set(by_split), sizes, kwargs["seed"]))

    monkeypatch.setattr(make_pilot_data, "load_config", config)
    monkeypatch.setattr(make_pilot_data, "resolve_path", Path)
    monkeypatch.setattr(make_pilot_data, "verify_manifest", manifest)
    monkeypatch.setattr(make_pilot_data, "file_sha256", lambda path: "parent-hash")
    monkeypatch.setattr(make_pilot_data, "load_split", read_split)
    monkeypatch.setattr(make_pilot_data, "freeze_splits", freeze)
    monkeypatch.setattr(sys, "argv", ["make_pilot_data"])
    make_pilot_data.main()
    assert reads == [(name, split) for name in ("searchqa", "hotpotqa") for split in ("train", "val")]
    assert all(
        parts == {"train", "val"} and sizes["test"] == 0 and seed == 17
        for _, parts, sizes, seed in generated
    )
