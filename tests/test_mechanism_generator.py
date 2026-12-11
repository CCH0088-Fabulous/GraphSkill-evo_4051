"""Exercise the published generator entry point and its prediction checks."""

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
    root = Path(__file__).resolve().parents[1]
    script = root / "outputs/exploration/summary/mechanism-analysis/generate.py"
    run = subprocess.run([sys.executable, str(script), "--help"], cwd=root,
                         capture_output=True, text=True, check=True)
    assert "--output" in run.stdout
    assert "--data-root" in run.stdout


def test_generator_rejects_shadowed_graph_skill(monkeypatch, tmp_path):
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
    rows, manifest, examples, config = validation_inputs
    rows[-1] = deepcopy(rows[0])
    with pytest.raises(ValueError):
        audit._audit_predictions(rows, manifest, examples, config, validation=True)


def test_development_validation_rejects_a_heldout_record(validation_inputs):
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
