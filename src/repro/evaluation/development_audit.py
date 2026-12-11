"""Re-score the development predictions used in the archived mechanism cases."""

import math
from collections import defaultdict
from statistics import mean
from typing import Any

from repro.evaluation.metrics import evaluate


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _result(status: str, **evidence: Any) -> dict[str, Any]:
    return {"status": status, **evidence}


def _same(actual: Any, expected: Any) -> bool:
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
