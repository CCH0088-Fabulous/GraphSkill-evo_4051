"""Audit preserved SearchQA development evidence without model or test inference."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any

from repro.artifacts.fingerprints import file_sha256
from repro.artifacts.store import RunStore
from repro.config import resolve_path
from repro.datasets.io import load_split
from repro.evaluation.development_replay import replay
from repro.evaluation.metrics import evaluate
from repro.inference.accounting import UsageLedger

SELECTORS = ("original", "ablation", "lexical_only", "improved")
SEEDS = (1, 2)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _result(status: str, **evidence: Any) -> dict[str, Any]:
    return {"status": status, **evidence}


def _check(function, *args, **kwargs) -> dict[str, Any]:
    try:
        return function(*args, **kwargs)
    except (FileNotFoundError, KeyError) as error:
        return _result("missing", error=str(error))
    except (ValueError, OSError, TypeError, AssertionError, StopIteration) as error:
        return _result("failed", error=f"{type(error).__name__}: {error}")


def _status(checks: dict[str, dict[str, Any]]) -> str:
    states = {check["status"] for check in checks.values()}
    if "failed" in states:
        return "failed"
    return "passed" if states == {"passed"} else "incomplete"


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


def _normalized_config(config: dict[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(config)
    for key in ("condition", "seed", "output_root"):
        normalized["experiment"].pop(key, None)
    normalized["evolution"].pop("selector", None)
    return normalized


def _run_path(exploration: Path, group: str, phase: str, recorded: str) -> Path:
    suffix = recorded.replace("\\", "/").split("/outputs/", 1)[1]
    path = (exploration / suffix).resolve()
    folder = (
        "searchqa-seed-replication-1130"
        if group.endswith(("-original", "-ablation"))
        else ("searchqa-dev-ablation-dec02")
    )
    expected_parent = exploration / folder / group / phase
    _require(path.parent == expected_parent.resolve(), f"Unexpected development path: {recorded}")
    _require(path.is_dir(), f"Missing development run directory: {path}")
    return path


def _audit_scope(configs: dict, summaries: dict, seed: int, selector: str) -> dict:
    condition = "ablation" if selector == "lexical_only" else selector
    for phase in ("evolution", "validation"):
        config = configs[phase]
        _require(summaries[phase]["status"] == "completed", f"{phase} is incomplete")
        _require(config["data"]["dataset"] == "searchqa", "Wrong dataset")
        _require(config["experiment"]["seed"] == seed, "Wrong seed")
        _require(config["experiment"]["allow_test"] is False, "Test-enabled development config")
        _require(config["experiment"]["condition"] == condition, "Wrong condition")
        _require(config["evolution"]["selector"] == selector, "Wrong actual selector")
    _require(
        _normalized_config(configs["evolution"]) == _normalized_config(configs["validation"]),
        "Evolution/validation settings differ",
    )
    return _result("passed", seed=seed, selector=selector, condition=condition)


def _audit_data(manifests: dict, data_root: Path) -> dict:
    external = _read(data_root / "split_manifest.json")
    _require(manifests["evolution"] == manifests["validation"] == external, "Data manifests differ")
    _require(external["dataset"] == "searchqa" and external["synthetic"] is False, "Wrong data identity")
    ids = {}
    for split, count in (("train", 100), ("val", 30)):
        entry = external["splits"][split]
        _require(entry["file"] == f"{split}.jsonl", "Unexpected development data filename")
        _require(file_sha256(data_root / entry["file"]) == entry["sha256"], f"{split} file SHA differs")
        examples = load_split(data_root, split, "searchqa")
        ids[split] = [row.id for row in examples]
        _require(len(ids[split]) == len(set(ids[split])) == count == entry["count"], "Wrong split size")
        _require(ids[split] == entry["ids"], f"{split} ordered IDs differ")
    _require(set(ids["train"]).isdisjoint(ids["val"]), "Train/validation overlap")
    return _result("passed", train_count=100, val_count=30, test_content_read=False)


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


def _audit_selected(runs: dict, summaries: dict, predictions: dict) -> dict:
    selected = runs["evolution"] / "upstream/best_skill.md"
    checksum = file_sha256(selected)
    _require(
        file_sha256(runs["validation"] / "skills/evaluated.md") == checksum,
        "Validation skill differs from selected skill",
    )
    records = _rows(runs["validation"] / "skills.jsonl")
    _require(
        any(row["skill_id"] == "evaluated" and row["sha256"] == checksum for row in records),
        "Validation skill receipt is missing or differs",
    )
    _require(
        {row["skill_id"] for row in predictions["validation"]} == {checksum},
        "Validation predictions belong to another skill",
    )
    best = summaries["evolution"]["best"]
    evaluation = "/".join(best["val_eval_dir"].replace("\\", "/").split("/")[-6:])
    selected_rows = [
        row
        for row in predictions["evolution"]
        if row["split"] == "val" and row["evaluation_id"] == evaluation and row["skill_id"] == checksum
    ]
    _require(len(selected_rows) == 30, "Selected candidate validation evidence is incomplete")
    _require(
        _same(mean(row["em"] for row in selected_rows), best["val_hard"])
        and _same(mean(row["f1"] for row in selected_rows), best["val_soft"]),
        "Selected candidate scores differ from its recorded best summary",
    )
    val = summaries["validation"]
    _require(val["n"] == 30 and val["split"] == "val", "Wrong validation summary scope")
    _require(
        all(_same(mean(row[key] for row in predictions["validation"]), val[key]) for key in ("em", "f1")),
        "Independent validation summary differs from recomputation",
    )
    return _result(
        "passed",
        sha256=checksum,
        selected_id=best["id"],
        independent_validation_calls=len(predictions["validation"]),
    )


def _audit_initialization(run: Path) -> dict:
    records = {row["skill_id"]: row for row in _rows(run / "skills.jsonl")}
    hashes = {path.stem: file_sha256(path) for path in sorted((run / "skills").glob("g0000*.md"))}
    population_size = _read(run / "config.json")["evolution"]["population_size"]
    _require(len(hashes) == population_size, "Initialization skill count differs from population_size")
    _require(
        all(records[name]["sha256"] == checksum for name, checksum in hashes.items()),
        "Initialization skill receipt differs",
    )
    return _result("passed", skills_sha256=hashes)


def _audit_ledger(run: Path, config: dict, summary: dict, prediction_count: int) -> dict:
    limits = config["budget"]
    ledger = UsageLedger(limits["max_calls"], limits["max_completion_tokens"])
    pending, starts = {}, {}
    retries = 0
    for row in _rows(run / "calls.jsonl"):
        call_id = row["call_id"]
        if row["event"] == "call_started":
            _require(call_id not in starts, "Duplicate ledger reservation")
            starts[call_id] = row
            pending[call_id] = ledger.begin_call(
                row["role"], row["reserved_completion_tokens"], row.get("metadata", {})
            )
            retries += row.get("metadata", {}).get("http_attempt", 1) > 1
        elif row["event"] == "call_finished":
            _require(
                call_id in pending and row["role"] == starts[call_id]["role"],
                "Unmatched or duplicate ledger completion",
            )
            ledger.finish_call(
                pending.pop(call_id),
                prompt_tokens=row.get("prompt_tokens"),
                completion_tokens=row.get("completion_tokens"),
                latency_s=row["latency_s"],
                status=row["status"],
            )
        else:
            raise ValueError(f"Unknown ledger event {row['event']}")
    actual = ledger.summary()
    _require(_same(actual, summary["usage"]), "Usage summary differs from replayed ledger")
    _require(
        actual["by_role"].get("target", {}).get("calls", 0) >= prediction_count,
        "Predictions exceed metered target requests",
    )
    _require(actual["charged_completion_tokens"] <= limits["max_completion_tokens"], "Token limit exceeded")
    return _result(
        "passed" if actual["usage_complete"] else "unverified",
        usage=actual,
        http_retries=retries,
        target_call_ids=[call_id for call_id, row in starts.items() if row["role"] == "target"],
    )


def _audit_source(path: Path, candidates: list[Path]) -> dict:
    source = _read(path)
    lock = _read(resolve_path("third_party/upstream.lock.json"))
    upstream = source["upstream"]
    _require(
        upstream["repository"] == lock["repository"] and upstream["commit"] == lock["commit"],
        "Captured upstream differs from source lock",
    )
    _require(upstream["tracked_source_clean"] is True, "Captured upstream tracked source is dirty")
    expected = source["project_python_sha256"]
    _require(bool(expected), "Empty captured project source map")
    matches = []
    for root in candidates:
        missing, different = [], []
        for relative, checksum in expected.items():
            target = (root / relative).resolve()
            _require(target.is_relative_to(root.resolve()), "Captured source path escapes source root")
            if not target.is_file():
                missing.append(relative)
            elif file_sha256(target) != checksum:
                different.append(relative)
        matches.append({"root": str(root), "missing": missing, "different": different})
        if not missing and not different:
            return _result(
                "passed",
                matched_root=str(root),
                matched_files=len(expected),
                source_json_sha256=file_sha256(path),
                upstream=source["upstream"],
                project_git_commit="not_recorded_by_source_schema",
            )
    return _result(
        "unverified",
        candidates=matches,
        captured_files=len(expected),
        source_json_sha256=file_sha256(path),
        project_git_commit="not_recorded_by_source_schema",
    )


def _audit_replay(run: Path) -> dict:
    result = replay(run)
    return _result(
        "passed",
        selector=result["selector"],
        train_evaluations=result["train_evaluations"],
        changed_membership=result["changed_membership"],
        changed_order_only=result["changed_order_only"],
        batches=[
            {
                key: batch[key]
                for key in (
                    "evaluation_id",
                    "actual_selected_ids",
                    "seed",
                    "observed_mutations",
                    "actual_vs_original_membership",
                )
            }
            for batch in result["batches"]
        ],
    )


def _audit_pair_identity(runs: dict, filename: str) -> dict:
    identity = _read(runs["evolution"] / filename)
    _require(identity == _read(runs["validation"] / filename), f"Evolution/validation {filename} differs")
    return _result("passed", identity=identity)


def _audit_group(runs: dict, seed: int, selector: str, data_root: Path, candidates: list[Path]) -> tuple:
    configs = {phase: _read(path / "config.json") for phase, path in runs.items()}
    summaries = {phase: _read(path / "run_summary.json") for phase, path in runs.items()}
    manifests = {phase: _read(path / "data_manifest.json") for phase, path in runs.items()}
    predictions = {phase: _rows(path / "predictions.jsonl") for phase, path in runs.items()}
    examples = {
        split: {row.id: row for row in load_split(data_root, split, "searchqa")} for split in ("train", "val")
    }
    checks = {
        "configuration": _check(_audit_scope, configs, summaries, seed, selector),
        "data_identity": _check(_audit_data, manifests, data_root),
        "selected_skill": _check(_audit_selected, runs, summaries, predictions),
        "initialization": _check(_audit_initialization, runs["evolution"]),
        "feedback_replay": _check(_audit_replay, runs["evolution"]),
        "model_identity": _check(_audit_pair_identity, runs, "model_identity.json"),
        "source_identity": _check(_audit_pair_identity, runs, "source.json"),
    }
    for phase in runs:
        checks[f"{phase}_metrics"] = _check(
            _audit_predictions,
            predictions[phase],
            manifests[phase],
            examples,
            configs[phase],
            validation=phase == "validation",
        )
        checks[f"{phase}_ledger"] = _check(
            _audit_ledger, runs[phase], configs[phase], summaries[phase], len(predictions[phase])
        )
        checks[f"{phase}_source"] = _check(_audit_source, runs[phase] / "source.json", candidates)
    report = {
        "seed": seed,
        "selector": selector,
        "status": _status(checks),
        "runs": {phase: str(path) for phase, path in runs.items()},
        "checks": checks,
    }
    state = {
        "config": _normalized_config(configs["evolution"]),
        "model": checks["model_identity"].get("identity"),
        "manifest": manifests["evolution"],
        "validation_call_ids": checks["validation_ledger"].get("target_call_ids", []),
        "initialization": checks["initialization"],
        "validation": {row["id"]: row for row in predictions["validation"]}
        if checks["validation_metrics"]["status"] == "passed"
        else None,
    }
    return report, state


def _plan_identity(exploration: Path) -> dict:
    current = exploration / "searchqa-dev-ablation-dec02"
    previous = exploration / "searchqa-seed-replication-1130"
    new_plan, old_plan = _read(current / "plan.json"), _read(previous / "plan.json")
    _require(file_sha256(current / "run.py") == new_plan["runner_sha256"], "Dec02 runner SHA differs")
    _require(file_sha256(previous / "run.py") == old_plan["runner_sha256"], "Nov30 runner SHA differs")
    _require(
        file_sha256(previous / "plan.json") == new_plan["previous_plan_sha256"], "Previous plan SHA differs"
    )
    return _result("passed", replay_script_historical_sha="not_separately_recorded_by_plan")


def _cross_group(states: dict) -> dict:
    _require(len(states) == 8, "Eight complete development groups are required for comparison")
    first = next(iter(states.values()))
    _require(first["model"] is not None, "Model identity is unavailable")
    for state in states.values():
        _require(state["config"] == first["config"], "Methods have unequal normalized settings or budgets")
        _require(state["model"] == first["model"], "Archived model identities differ")
        _require(state["manifest"] == first["manifest"], "Archived data manifests differ")
    validation_calls = set()
    for state in states.values():
        identifiers = state["validation_call_ids"]
        _require(
            len(identifiers) >= 30 and len(identifiers) == len(set(identifiers)),
            "Independent validation call records are incomplete",
        )
        _require(validation_calls.isdisjoint(identifiers), "Validation request IDs are reused across runs")
        validation_calls.update(identifiers)
    for seed in SEEDS:
        initial = states[f"seed-{seed}-original"]["initialization"]
        _require(initial["status"] == "passed", "Original initialization was not verified")
        for selector in SELECTORS:
            candidate = states[f"seed-{seed}-{selector}"]["initialization"]
            _require(candidate == initial, f"Seed {seed} initialization differs across methods")
    return _result(
        "passed",
        groups=8,
        upstream_model_revision=first["model"].get("source_revision"),
        model_revision_scope="archived fingerprints compared; upstream model revision unverified",
    )


def _paired(states: dict) -> list[dict]:
    paired = []
    for seed in SEEDS:
        original = states.get(f"seed-{seed}-original", {}).get("validation")
        if original is None:
            continue
        for selector in SELECTORS[1:]:
            actual = states.get(f"seed-{seed}-{selector}", {}).get("validation")
            if actual is None or actual.keys() != original.keys():
                continue
            paired.append(
                {
                    "seed": seed,
                    "selector": selector,
                    "n": len(actual),
                    "gained_ids": [key for key in actual if actual[key]["em"] > original[key]["em"]],
                    "lost_ids": [key for key in actual if actual[key]["em"] < original[key]["em"]],
                    "delta_em": mean(actual[key]["em"] - original[key]["em"] for key in actual),
                    "delta_f1": mean(actual[key]["f1"] - original[key]["f1"] for key in actual),
                }
            )
    return paired


def audit_development(
    exploration_root: Path, data_root: Path, source_roots: list[Path], report_root: Path
) -> Path:
    exploration, data_root = resolve_path(exploration_root), resolve_path(data_root)
    source_roots = [resolve_path(path) for path in source_roots]
    source_plan = exploration / "searchqa-dev-ablation-dec02/results.json"
    reported = _read(source_plan)["development"]
    expected = {f"seed-{seed}-{selector}" for seed in SEEDS for selector in SELECTORS}
    _require(set(reported) == expected, "The development index must contain exactly eight groups")
    runs = {
        name: {
            phase: _run_path(exploration, name, phase, entry[phase]) for phase in ("evolution", "validation")
        }
        for name, entry in reported.items()
    }
    evidence = {
        path for group in runs.values() for run in group.values() for path in run.rglob("*") if path.is_file()
    }
    evidence.update(
        (
            source_plan,
            exploration / "searchqa-dev-ablation-dec02/plan.json",
            exploration / "searchqa-dev-ablation-dec02/run.py",
            exploration / "searchqa-seed-replication-1130/plan.json",
            exploration / "searchqa-seed-replication-1130/run.py",
        )
    )
    before = {str(path): file_sha256(path) for path in sorted(evidence)}
    store = RunStore(resolve_path(report_root))
    groups, states = {}, {}
    for name, paths in sorted(runs.items()):
        seed, selector = int(name.split("-")[1]), name.split("-", 2)[2]
        try:
            groups[name], states[name] = _audit_group(paths, seed, selector, data_root, source_roots)
        except (FileNotFoundError, KeyError) as error:
            groups[name] = {
                "seed": seed,
                "selector": selector,
                "status": "incomplete",
                "checks": {"required_metadata": _result("missing", error=str(error))},
            }
        except (ValueError, OSError, TypeError) as error:
            groups[name] = {
                "seed": seed,
                "selector": selector,
                "status": "failed",
                "checks": {"required_metadata": _result("failed", error=str(error))},
            }
    checks = {
        "plan_identity": _check(_plan_identity, exploration),
        "fair_comparison": _check(_cross_group, states),
    }
    after = {str(path): file_sha256(path) for path in sorted(evidence)}
    checks["source_preservation"] = _result("passed" if before == after else "failed", files=len(before))
    overall = {**checks, **{name: {"status": group["status"]} for name, group in groups.items()}}
    result = {
        "schema_version": 1,
        "purpose": "historical_development_evidence_audit",
        "status": _status(overall),
        "split_scope": ["train", "val"],
        "model_requests": 0,
        "source_roots": list(map(str, source_roots)),
        "data_root": str(data_root),
        "groups": groups,
        "checks": checks,
        "paired": _paired(states),
    }
    store.save_json("audit-results.json", result)
    store.save_json("source-sha256.json", before)
    with (store.path / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        columns = ["seed", "selector", "status", "metrics_status", "n", "correct", "em", "f1"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for group in groups.values():
            metrics = group["checks"].get("validation_metrics", {})
            writer.writerow(
                {
                    "seed": group["seed"],
                    "selector": group["selector"],
                    "status": group["status"],
                    "metrics_status": metrics.get("status", "missing"),
                    "n": metrics.get("predictions"),
                    "correct": len(metrics.get("correct_ids", [])),
                    "em": metrics.get("em"),
                    "f1": metrics.get("f1"),
                }
            )
    return store.path
