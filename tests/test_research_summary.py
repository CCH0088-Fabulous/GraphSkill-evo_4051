"""Synthetic score-only metadata checks avoid test answer content and model calls."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from repro.evaluation import research_summary as report


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _run(tmp_path, condition="original", skill=b"frozen skill\\n"):
    run = tmp_path / "run"
    identifiers = [f"test-{index}" for index in range(50)]
    checksum = hashlib.sha256(skill).hexdigest()
    config = {
        "data": {"dataset": "searchqa"},
        "experiment": {"seed": 1, "condition": condition, "allow_test": True},
        "evolution": {"selector": "original"},
        "model": {
            "backend": "transformers",
            "temperature": 0.6,
            "max_completion_tokens": 4096,
            "local_path": "old/model",
            "base_url": "http://localhost",
            "api_key_env": "KEY",
        },
        "budget": {"max_calls": 600, "max_completion_tokens": 2000000},
    }
    usage = {
        "calls": 50,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "charged_completion_tokens": 50,
        "unknown_usage_calls": 0,
        "pending_calls": 0,
        "failed_calls": 0,
        "usage_complete": True,
        "sum_call_latency_s": 100.0,
    }
    summary = {
        "status": "completed",
        "dataset": "searchqa",
        "condition": condition,
        "split": "test",
        "n": 50,
        "em": 0.5,
        "f1": 0.5,
        "usage": usage,
    }
    manifest = {
        "dataset": "searchqa",
        "splits": {"test": {"ids": identifiers, "count": 50, "sha256": "fixed-test-bytes"}},
    }
    for name, value in (
        ("config.json", config),
        ("run_summary.json", summary),
        ("data_manifest.json", manifest),
        (
            "model_identity.json",
            {
                "fingerprint_sha256": "frozen-model",
                "backend": "transformers",
                "precision": "bfloat16",
                "attention_implementation": "sdpa",
                "device": "cuda:0",
            },
        ),
        (
            "environment.json",
            {"python": "3.12.0 fixture", "packages": {"torch": "fixture", "transformers": "fixture"}},
        ),
    ):
        _json(run / name, value)
    skill_path = run / "skills/evaluated.md"
    skill_path.parent.mkdir()
    skill_path.write_bytes(skill)
    rows = [
        {
            "id": identifier,
            "split": "test",
            "condition": condition,
            "skill_id": checksum,
            "em": int(index < 25),
            "f1": float(index < 25),
            "latency_s": 2.0,
        }
        for index, identifier in enumerate(identifiers)
    ]
    (run / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (run / "gpu.jsonl").write_text(json.dumps({"name": "fixture GPU", "memory_used_mib": None}) + "\n")
    return run


def _load(run, condition="original"):
    return report._load_run(
        run,
        panel="selector-test",
        dataset="searchqa",
        seed=1,
        condition=condition,
        version="historical-fixture",
        origin="historical_cached_evaluation",
        evidence={},
    )


def test_metadata_audit_uses_only_scores_and_keeps_unknown_usage(tmp_path):
    run = _run(tmp_path)
    summary = json.loads((run / "run_summary.json").read_text())
    summary["usage"].update(prompt_tokens=None, unknown_usage_calls=1, usage_complete=False)
    _json(run / "run_summary.json", summary)

    row = _load(run)

    assert row["em_percent"] == row["f1_percent"] == 50.0
    assert row["mean_question_latency_s"] == 2.0
    assert row["prompt_tokens"] is None and row["usage_complete"] is False
    assert row["gpu_name"] == "fixture GPU"


@pytest.mark.parametrize("change", ["duplicate_id", "summary", "skill"])
def test_metadata_audit_rejects_inconsistent_evidence(tmp_path, change):
    run = _run(tmp_path)
    if change == "duplicate_id":
        path = run / "predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1]["id"] = rows[0]["id"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    elif change == "summary":
        summary = json.loads((run / "run_summary.json").read_text())
        summary["f1"] = 0.9
        _json(run / "run_summary.json", summary)
    else:
        (run / "skills/evaluated.md").write_bytes(b"changed")
    with pytest.raises(ValueError):
        _load(run)


@pytest.mark.parametrize("field", ["_decoder", "_model", "_budget", "_test_ids"])
def test_panel_validation_rejects_unmatched_protocol(tmp_path, field):
    first = _load(_run(tmp_path))
    second = deepcopy(first)
    if field == "_test_ids":
        second[field][-1] = "other-id"
    else:
        second[field]["changed"] = "different"
    with pytest.raises(ValueError):
        report._validate_nodes([first, second])


def test_costs_deduplicate_cached_runs_and_preserve_unknown_totals(tmp_path):
    historical = _load(_run(tmp_path))
    current = deepcopy(historical)
    current["_run_key"] = "different/new-run"
    current["source_run"] = "different/new-run"
    current["record_origin"] = "new_frozen_evaluation"
    current["prompt_tokens"] = None

    rows, totals = report._costs([historical, deepcopy(historical), current])

    assert len(rows) == 2
    assert totals["historical_cached_evaluation"]["calls"] == 50
    assert totals["new_frozen_evaluation"]["prompt_tokens"] is None
    assert totals["whole_project_gpu_hours"] is None
    assert totals["whole_project_allocation_status"] == "unknown"


def test_reused_questions_and_same_skill_are_explicit(tmp_path):
    first = _load(_run(tmp_path))
    second = deepcopy(first)
    second["seed"] = 2
    aggregate = report._aggregate([first, second])[0]
    assert aggregate["seed_count"] == 2 and aggregate["unique_test_ids"] == aggregate["n_per_seed"] == 50

    second["seed"] = 1
    second["condition"] = "improved"
    second["gpu_name"] = "new GPU"
    second["f1_percent"] += 1
    groups = report._same_skill_groups([first, second])
    assert len(groups) == 1
    assert groups[0]["conditions"] == ["original", "improved"]
    assert {row["gpu_name"] for row in groups[0]["evaluations"]} == {"fixture GPU", "new GPU"}


def test_incomplete_new_batch_cannot_publish_a_complete_table(tmp_path, monkeypatch):
    monkeypatch.setattr(
        report, "load_config", lambda *args, **kwargs: {"experiment": {"output_root": str(tmp_path)}}
    )
    with pytest.raises(ValueError, match="incomplete"):
        report.summarize_research(tmp_path / "active-batch")
    assert not (tmp_path / "reports/research-summary").exists()


@pytest.mark.parametrize("condition,skill", [("no_skill", b""), ("initial_skill", b"initial skill")])
def test_baseline_skill_archive_conventions(tmp_path, condition, skill):
    row = _load(_run(tmp_path, condition=condition, skill=skill), condition=condition)
    assert row["condition"] == condition
    assert row["selected_skill_sha256"] == hashlib.sha256(skill).hexdigest()


def test_development_costs_keep_phase_and_bind_audited_usage(tmp_path):
    exploration = tmp_path / "exploration"
    groups = {}
    usage = {
        "calls": 1,
        "prompt_tokens": 2,
        "completion_tokens": 1,
        "charged_completion_tokens": 1,
        "unknown_usage_calls": 0,
        "pending_calls": 0,
        "failed_calls": 0,
        "usage_complete": True,
        "sum_call_latency_s": 0.5,
        "by_role": {"target": {"calls": 1}},
    }
    for seed in (1, 2):
        for selector in ("original", "ablation", "lexical_only", "improved"):
            name = f"seed-{seed}-{selector}"
            runs, checks = {}, {}
            for phase in ("evolution", "validation"):
                run = exploration / name / phase / "run"
                _json(run / "run_summary.json", {"status": "completed", "usage": usage})
                _json(
                    run / "config.json",
                    {
                        "data": {"dataset": "searchqa"},
                        "experiment": {"seed": seed},
                        "evolution": {"selector": selector},
                        "budget": {"max_calls": 600, "max_completion_tokens": 2000000},
                    },
                )
                runs[phase] = str(run)
                checks[phase + "_ledger"] = {"usage": usage}
            groups[name] = {"runs": runs, "checks": checks}
    _json(
        exploration / "summary/development-audit/audit-results.json", {"status": "passed", "groups": groups}
    )

    costs = report._development_costs(exploration, [], {})
    _, totals = report._costs(costs)

    assert len(costs) == 16
    assert {row["phase"] for row in costs} == {"evolution_including_initialization", "validation"}
    assert totals["historical_cached_evaluation"]["calls"] == 16
    assert totals["new_frozen_evaluation"]["calls"] == 0

    run = costs[0]["_run_key"]
    changed_usage = {**usage, "prompt_tokens": 99}
    _json(Path(run) / "run_summary.json", {"status": "completed", "usage": changed_usage})
    with pytest.raises(ValueError, match="P1 audited usage differs"):
        report._development_costs(exploration, [], {})
