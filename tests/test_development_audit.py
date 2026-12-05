"""Synthetic archived records exercise development-audit acceptance boundaries."""

import hashlib
import json
from copy import deepcopy

import pytest

from repro.contracts import QAExample
from repro.evaluation import development_audit as audit
from repro.inference.accounting import UsageLedger


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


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


def test_correct_metrics_do_not_make_missing_source_a_complete_audit(
    tmp_path, validation_inputs,
):
    rows, manifest, examples, config = validation_inputs
    metrics = audit._audit_predictions(
        rows, manifest, examples, config, validation=True,
    )
    source_path = tmp_path / "source.json"
    _write_json(source_path, {
        "project_python_sha256": {"runtime.py": "a" * 64},
        "upstream": {
            "repository": "https://github.com/ruisun7/GraphSkillEvo.git",
            "commit": "722a8a913b05dc9d1b4078f0bec604cde4dc7529",
            "tracked_source_clean": True,
        },
    })
    source = audit._audit_source(source_path, [])
    assert metrics["status"] == "passed"
    assert source["status"] != "passed"
    assert audit._status({"predictions": metrics, "source": source}) == "incomplete"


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


@pytest.mark.parametrize("usage_state", ["unknown", "pending"])
def test_unknown_or_pending_usage_cannot_pass_accounting(tmp_path, usage_state):
    records = []
    ledger = UsageLedger(max_calls=10, max_completion_tokens=100, sink=records.append)
    call_id = ledger.begin_call("target", 10)
    if usage_state == "unknown":
        ledger.finish_call(
            call_id, prompt_tokens=None, completion_tokens=None, latency_s=1.0,
        )
    (tmp_path / "calls.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8",
    )
    result = audit._audit_ledger(
        tmp_path,
        {"budget": {"max_calls": 10, "max_completion_tokens": 100}},
        {"usage": ledger.summary()},
        prediction_count=0,
    )
    assert result["status"] != "passed"
    assert not result["usage"]["usage_complete"]
    count = "unknown_usage_calls" if usage_state == "unknown" else "pending_calls"
    assert result["usage"][count] == 1


@pytest.mark.parametrize("tamper", ["file", "upstream_commit", "upstream_dirty"])
def test_changed_source_evidence_cannot_match_the_archive(tmp_path, tamper):
    source_root = tmp_path / "snapshot"
    source_root.mkdir()
    runtime = source_root / "runtime.py"
    runtime.write_bytes(b"original synthetic runtime\n")
    source = tmp_path / "source.json"
    record = {
        "project_python_sha256": {
            "runtime.py": hashlib.sha256(runtime.read_bytes()).hexdigest(),
        },
        "upstream": {
            "repository": "https://github.com/ruisun7/GraphSkillEvo.git",
            "commit": "722a8a913b05dc9d1b4078f0bec604cde4dc7529",
            "tracked_source_clean": True,
        },
    }
    _write_json(source, record)
    assert audit._audit_source(source, [source_root])["status"] == "passed"
    if tamper == "file":
        runtime.write_bytes(b"changed synthetic runtime\n")
    else:
        if tamper == "upstream_commit":
            record["upstream"]["commit"] = "f" * 40
        else:
            record["upstream"]["tracked_source_clean"] = False
        _write_json(source, record)
    result = audit._check(audit._audit_source, source, [source_root])
    assert result["status"] != "passed"


def test_same_selected_skill_retains_two_independent_validations(tmp_path):
    checksum = hashlib.sha256(b"same synthetic selected skill\n").hexdigest()
    cases = []
    for name, independent_score in (("first", 1.0), ("second", 0.0)):
        runs = {
            "evolution": tmp_path / name / "evolution",
            "validation": tmp_path / name / "validation",
        }
        for path in (
            runs["evolution"] / "upstream/best_skill.md",
            runs["validation"] / "skills/evaluated.md",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"same synthetic selected skill\n")
        receipt = {"skill_id": "evaluated", "sha256": checksum}
        (runs["validation"] / "skills.jsonl").write_text(
            json.dumps(receipt) + "\n", encoding="utf-8",
        )
        evaluation = f"synthetic/{name}/candidate/val"
        summaries = {
            "evolution": {
                "best": {
                    "id": "g0001_i0000", "val_eval_dir": evaluation,
                    "val_hard": 1.0, "val_soft": 1.0,
                },
            },
            "validation": {
                "n": 30, "split": "val",
                "em": independent_score, "f1": independent_score,
            },
        }
        predictions = {
            "evolution": [
                {
                    "split": "val", "evaluation_id": evaluation,
                    "skill_id": checksum, "em": 1.0, "f1": 1.0,
                }
                for _ in range(30)
            ],
            "validation": [
                {"skill_id": checksum, "em": independent_score, "f1": independent_score}
                for _ in range(30)
            ],
        }
        cases.append((runs, summaries, predictions))

    results = [audit._audit_selected(*case) for case in cases]
    assert [result["status"] for result in results] == ["passed", "passed"]
    assert [result["sha256"] for result in results] == [checksum, checksum]
    assert [result["independent_validation_calls"] for result in results] == [30, 30]

    runs, summaries, predictions = cases[1]
    summaries["validation"]["em"] = 1.0
    with pytest.raises(ValueError, match="Independent validation"):
        audit._audit_selected(runs, summaries, predictions)


def test_lexical_only_is_checked_by_selector_with_ablation_condition(validation_inputs):
    _, _, _, original = validation_inputs
    config = deepcopy(original)
    config["experiment"]["condition"] = "ablation"
    config["evolution"]["selector"] = "lexical_only"
    configs = {"evolution": config, "validation": deepcopy(config)}
    summaries = {
        "evolution": {"status": "completed"},
        "validation": {"status": "completed"},
    }
    result = audit._audit_scope(configs, summaries, 1, "lexical_only")
    assert result["status"] == "passed"
    assert result["selector"] == "lexical_only"
    assert result["condition"] == "ablation"

    configs["validation"]["evolution"]["selector"] = "ablation"
    with pytest.raises(ValueError, match="actual selector"):
        audit._audit_scope(configs, summaries, 1, "lexical_only")


def test_initialization_requires_the_configured_population_size(tmp_path):
    run = tmp_path / "evolution"
    _write_json(run / "config.json", {"evolution": {"population_size": 2}})
    receipts = []
    for index in range(2):
        skill = run / "skills" / f"g0000_i{index:04d}.md"
        skill.parent.mkdir(parents=True, exist_ok=True)
        skill.write_bytes(f"synthetic initial skill {index}\n".encode())
        receipts.append({
            "skill_id": skill.stem,
            "sha256": hashlib.sha256(skill.read_bytes()).hexdigest(),
        })
    (run / "skills.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in receipts), encoding="utf-8",
    )
    assert audit._audit_initialization(run)["status"] == "passed"

    (run / "skills/g0000_i0001.md").unlink()
    with pytest.raises(ValueError):
        audit._audit_initialization(run)


@pytest.mark.parametrize("reused_id_scope", ["within_group", "between_groups"])
def test_comparison_requires_distinct_validation_call_ids(reused_id_scope):
    states = {}
    for seed in audit.SEEDS:
        for selector in audit.SELECTORS:
            name = f"seed-{seed}-{selector}"
            states[name] = {
                "config": {"same_normalized_setting": True},
                "model": {"fingerprint_sha256": "a" * 64, "source_revision": None},
                "manifest": {"dataset": "searchqa"},
                "initialization": {
                    "status": "passed",
                    "skills_sha256": {"initial": f"synthetic-initial-seed-{seed}"},
                },
                "validation_call_ids": [
                    f"{name}-call-{index}" for index in range(30)
                ],
            }
    assert audit._cross_group(states)["status"] == "passed"

    group = states["seed-2-improved"]["validation_call_ids"]
    if reused_id_scope == "within_group":
        group[0] = group[1]
    else:
        group[0] = states["seed-1-original"]["validation_call_ids"][0]
    with pytest.raises(ValueError):
        audit._cross_group(states)
