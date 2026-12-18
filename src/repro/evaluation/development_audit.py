# 逐题复核机制分析所引用的 SearchQA 开发预测。对齐冻结题目、参考答案和条件，再用统一规则复算评分。
"""Re-score the development predictions used in the archived mechanism cases."""

import math
from collections import defaultdict
from statistics import mean
from typing import Any

from repro.evaluation.metrics import evaluate


def _require(condition: bool, message: str) -> None:
    # 接收检查结果与错误说明。检查失败时终止审计，成功时直接返回。
    if not condition:
        raise ValueError(message)


def _result(status: str, **evidence: Any) -> dict[str, Any]:
    # 接收审计状态和证据字段，返回包含状态和证据的结果字典。
    return {"status": status, **evidence}


def _same(actual: Any, expected: Any) -> bool:
    # 接收实际值和期望值，递归比较字典，浮点数允许极小误差，返回是否一致。
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_same(actual[key], expected[key]) for key in actual)
    if isinstance(actual, float) or isinstance(expected, float):
        return (
            isinstance(actual, (int, float))
            and isinstance(expected, (int, float))
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10)
        )
    return actual == expected


def _audit_predictions(
    rows: list[dict], manifest: dict, examples: dict, config: dict, *, validation: bool
) -> dict:
    # 接收逐题记录、冻结清单、标准样本索引、配置与验证标志。
    # 返回重评分核验结果，包括评分均值、评估组数和独立验证答对的题目。
    groups = defaultdict(list)
    for row in rows:
        split = row["split"]
        _require(
            split in {"train", "val"} and (not validation or split == "val"),
            "Non-development prediction encountered",
        )
        sample = examples[split][row["id"]]
        _require(
            row["question"] == sample.question and tuple(row["gold_answers"]) == sample.answers,
            f"Question/reference differs: {row['id']}",
        )
        _require(
            row["dataset"] == "searchqa" and row["condition"] == config["experiment"]["condition"],
            "Prediction dataset/condition differs",
        )
        # 结合结束原因和归档标志识别截断，复核时按原运行规则将失败或截断记为零。
        truncated = row.get("output_truncated", False) or row.get("finish_reason") == "length"
        scored = row["status"] == "ok" and not truncated
        score = evaluate(row["raw_output"] if scored else "", row["gold_answers"], dataset="searchqa")
        if not scored:
            score.update(answer="", em=0.0, f1=0.0)
        _require(score["answer"] == row["predicted_answer"], f"Extracted answer differs: {row['id']}")
        _require(
            all(_same(score[key], row[key]) for key in ("em", "f1")), f"Prediction scores differ: {row['id']}"
        )
        groups[split, row.get("evaluation_id", ""), row["skill_id"]].append(row)
    _require(bool(rows), "Empty predictions")
    for (split, _, _), group in groups.items():
        # 分组检查重复和越界的题，再单独检查验证组是否正好覆盖冻结的 30 道题。
        identifiers = [row["id"] for row in group]
        _require(len(identifiers) == len(set(identifiers)), "Duplicate evaluation IDs")
        _require(set(identifiers) <= set(manifest["splits"][split]["ids"]), "IDs outside fixed split")
        if split == "val":
            _require(
                len(identifiers) == 30 and set(identifiers) == set(manifest["splits"]["val"]["ids"]),
                "Validation is not the exact fixed 30 IDs",
            )
    if validation:
        _require(len(rows) == 30 and len(groups) == 1, "Validation must be one independent 30-ID evaluation")
    return _result(
        "passed",
        predictions=len(rows),
        evaluations=len(groups),
        em=mean(row["em"] for row in rows),
        f1=mean(row["f1"] for row in rows),
        correct_ids=[row["id"] for row in rows if row["em"] == 1] if validation else [],
    )
