# 检查机制证据生成器对上游身份、固定开发题、原始上下文、父子图和失败原子发布的要求。
"""Exercise the published generator entry point and its prediction checks."""

import hashlib
import json
import runpy
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from repro.contracts import QAExample
from repro.evaluation import development_audit as audit


def test_generator_help():
    # 运行生成器的帮助命令，检查入口可加载并公开必要参数。
    root = Path(__file__).resolve().parents[1]
    script = root / "outputs/exploration/summary/mechanism-analysis/generate.py"
    run = subprocess.run([sys.executable, str(script), "--help"], cwd=root,
                         capture_output=True, text=True, check=True)
    assert "--output" in run.stdout
    assert "--data-root" in run.stdout


def test_generator_rejects_shadowed_graph_skill(monkeypatch, tmp_path):
    # 通过替身注入不同位置的上游模块，确认生成器拒绝使用非锁定来源。
    root = Path(__file__).resolve().parents[1]
    script = root / "outputs/exploration/summary/mechanism-analysis/generate.py"
    pinned = runpy.run_path(str(script))["pinned_graph_skill"]
    monkeypatch.setitem(pinned.__globals__, "verify_upstream", lambda: None)
    other = SimpleNamespace(__file__=str(tmp_path / "graph_skill.py"))
    monkeypatch.setitem(sys.modules, "graphskillevo", SimpleNamespace(graph_skill=other))
    with pytest.raises(RuntimeError, match="differs from the pinned source"):
        pinned()


@pytest.fixture
def validation_inputs():
    # 构造已固定的开发验证预测、样本和清单，供评分审计测试使用。
    validation = {
        f"val-{index}": QAExample(
            f"val-{index}", "searchqa", "val",
            f"Synthetic question {index}", "", ("synthetic answer",),
        )
        for index in range(30)
    }
    heldout = QAExample(
        "heldout", "searchqa", "test", "Synthetic held-out question", "",
        ("synthetic answer",),
    )
    examples = {"train": {}, "val": validation, "test": {"heldout": heldout}}
    manifest = {
        "dataset": "searchqa",
        "splits": {
            split: {"count": len(items), "ids": list(items)}
            for split, items in examples.items()
        },
    }
    config = {
        "data": {"dataset": "searchqa"},
        "experiment": {"condition": "original", "seed": 1, "allow_test": False},
        "evolution": {"selector": "original"},
    }
    rows = [
        {
            "id": example.id,
            "dataset": "searchqa",
            "split": "val",
            "condition": "original",
            "skill_id": "selected",
            "evaluation_id": "validation-1",
            "question": example.question,
            "gold_answers": list(example.answers),
            "raw_output": "<answer>synthetic answer</answer>",
            "predicted_answer": "synthetic answer",
            "em": 1.0,
            "f1": 1.0,
            "status": "ok",
            "output_truncated": False,
            "latency_s": 1.0,
        }
        for example in validation.values()
    ]
    return rows, manifest, examples, config


def test_validation_rejects_a_duplicate_even_with_the_expected_row_count(
    validation_inputs,
):
    # 接收验证样本夹具，制造行数不变但题目重复的记录，断言审计拒绝。
    rows, manifest, examples, config = validation_inputs
    rows[-1] = deepcopy(rows[0])
    with pytest.raises(ValueError):
        audit._audit_predictions(rows, manifest, examples, config, validation=True)


def test_development_validation_rejects_a_heldout_record(validation_inputs):
    # 将夹具中一条记录改到留出测试分区，断言开发审计拒绝。
    rows, manifest, examples, config = validation_inputs
    example = examples["test"]["heldout"]
    rows[0].update(
        id=example.id, split="test", question=example.question,
        gold_answers=list(example.answers),
    )
    with pytest.raises(ValueError):
        audit._audit_predictions(rows, manifest, examples, config, validation=True)


@pytest.mark.parametrize("invalid_output", ["length", "finish_reason_length", "error"])
def test_failed_or_truncated_empty_answers_keep_zero_scores(
    validation_inputs, invalid_output,
):
    # 接收验证夹具和失败情形，核对空参考也不会给请求失败或截断的预测加分。
    rows, manifest, examples, config = validation_inputs
    example = examples["val"]["val-0"]
    examples["val"]["val-0"] = QAExample(
        example.id, example.dataset, example.split, example.question,
        example.context, ("",),
    )
    rows[0].update(
        gold_answers=[""], raw_output="<answer></answer>",
        predicted_answer="", em=0.0, f1=0.0,
        status="error" if invalid_output == "error" else "ok",
        finish_reason="length" if invalid_output != "error" else "stop",
        output_truncated=invalid_output == "length",
    )
    result = audit._audit_predictions(
        rows, manifest, examples, config, validation=True,
    )
    assert result["status"] == "passed"
    assert result["em"] == pytest.approx(29 / 30)
    assert result["f1"] == pytest.approx(29 / 30)
    assert "val-0" not in result["correct_ids"]


@pytest.mark.parametrize("split", ["train", "val"])
def test_external_context_must_match_every_original_run(tmp_path, split):
    # 以临时数据替换一个分区，验证上下文指纹须同时和每份原始运行一致。
    root = Path(__file__).resolve().parents[1]
    generator = runpy.run_path(str(root / "outputs/exploration/summary/mechanism-analysis/generate.py"))
    rows = {"id": "q", "question": "Q", "answers": ["A"], "context": "original"}
    splits = {}
    before = {}
    relative = generator["relative"]
    for name in ("train", "val"):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps(rows) + "\n")
        before[relative(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        splits[name] = {"sha256": before[relative(path)]}
    runs = [tmp_path / "first", tmp_path / "second"]
    local = tmp_path / "split_manifest.json"
    local.write_text(json.dumps({"splits": splits}))
    for run in runs:
        run.mkdir()
        (run / "data_manifest.json").write_bytes(local.read_bytes())
    verify = generator["verify_development_splits"]
    verify(tmp_path, runs, before)

    path = tmp_path / f"{split}.jsonl"
    path.write_text(json.dumps({**rows, "context": "changed"}) + "\n")
    before[relative(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Even a matching external manifest and first run cannot vouch for the second run.
    splits[split]["sha256"] = before[relative(path)]
    local.write_text(json.dumps({"splits": splits}))
    (runs[0] / "data_manifest.json").write_bytes(local.read_bytes())
    with pytest.raises(ValueError, match=rf"{split}\.jsonl checksum.*second"):
        verify(tmp_path, runs, before)


@pytest.mark.parametrize("missing", ["parent", "child"])
def test_case_requires_both_graphs_from_the_selected_operation(tmp_path, missing):
    # 接收临时运行位置和待缺失的图类型，验证缺父图或子图都会中止案例生成。
    root = Path(__file__).resolve().parents[1]
    generator = runpy.run_path(str(root / "outputs/exploration/summary/mechanism-analysis/generate.py"))
    op = {"child_id": "chosen-child", "selected_parents": [{"id": "chosen-parent"}]}
    gen = {"generation": 3, "operator_records": [op]}
    (tmp_path / "history.jsonl").write_text(json.dumps(gen) + "\n")
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    for role in ("child", "parent"):
        (graphs / f"chosen-{role}.mmd").write_text("graph TD\n")
    path = graphs / f"chosen-{missing}.mmd"
    path.unlink()
    with pytest.raises(FileNotFoundError, match=f"Missing {missing} graph"):
        generator["case_operation"](tmp_path, "sample", 3, "chosen-child")
    path.write_text("graph TD\n")
    assert generator["case_operation"](tmp_path, "sample", 3, "chosen-child") == (gen, op)


@pytest.mark.parametrize("prepared", [False, True])
def test_mechanism_failure_does_not_publish_and_same_name_can_retry(tmp_path, monkeypatch, prepared):
    # 模拟临时输出生成失败，断言发布目录不残留半成品，并能在修复后用同一名称重试。
    root = Path(__file__).resolve().parents[1]
    script = root / "outputs/exploration/summary/mechanism-analysis/generate.py"
    main = runpy.run_path(str(script))["main"]
    dest = tmp_path / "report"
    if prepared:
        dest.mkdir()
        (dest / "generation-attempts.json").write_bytes(b"[]")
    monkeypatch.setitem(main.__globals__, "OUTPUT_BASE", tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script), "--output", str(dest)])
    skill = tmp_path / "child.md"

    def build(stage, _data_root):
        # 接收临时输出与数据位置，作为替身生成器复现失败或成功发布场景。
        (stage / "failure-pool.json").write_bytes(b"[]")
        (stage / "child.md").write_bytes(skill.read_bytes())
        return {"cases": 1}

    monkeypatch.setitem(main.__globals__, "generate", build)
    with pytest.raises(FileNotFoundError):
        main()
    assert not (dest / "failure-pool.json").exists()
    assert dest.exists() == prepared
    skill.write_bytes(b"restored")
    main()
    assert (dest / "child.md").read_bytes() == b"restored"
    if prepared:
        assert (dest / "generation-attempts.json").read_bytes() == b"[]"
    with pytest.raises(FileExistsError):
        main()
