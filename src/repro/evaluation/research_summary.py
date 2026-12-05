"""Build two provenance-checked research panels from preserved evaluation metadata."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from repro.artifacts.fingerprints import file_sha256
from repro.artifacts.store import RunStore
from repro.config import PROJECT_ROOT, load_config, resolve_path

_MAIN_CONDITIONS = ("no_skill", "initial_skill", "original", "improved")
_SELECTORS = ("original", "ablation", "lexical_only", "improved")
_COUNTS = {"searchqa": 50, "hotpotqa": 1000}
_USAGE_FIELDS = (
    "calls",
    "prompt_tokens",
    "completion_tokens",
    "unknown_usage_calls",
    "pending_calls",
    "failed_calls",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _track(path: Path, evidence: dict[str, str]) -> None:
    key = str(path.resolve())
    checksum = file_sha256(path)
    _require(key not in evidence or evidence[key] == checksum, f"Source changed while reading: {path}")
    evidence[key] = checksum


def _read(path: Path, evidence: dict[str, str]) -> Any:
    _track(path, evidence)
    return json.loads(path.read_text(encoding="utf-8"))


def _one(paths, description: str) -> Path:
    matches = sorted(paths)
    _require(len(matches) == 1, f"Expected one {description}; found {len(matches)}")
    return matches[0]


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _legacy(recorded: str, root: Path) -> Path:
    normalized = recorded.replace("\\", "/")
    _require("/outputs/" in normalized, "Historical path has no recorded outputs root")
    path = (root / normalized.split("/outputs/", 1)[1]).resolve()
    _require(path.is_relative_to(root.resolve()), "Historical path escapes its result root")
    return path


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _prediction_metadata(run: Path, evidence: dict) -> list[dict]:
    path = run / "predictions.jsonl"
    _track(path, evidence)
    keys = ("id", "split", "condition", "skill_id", "em", "f1", "latency_s")
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                rows.append({key: record.get(key) for key in keys})
    return rows


def _hardware(run: Path, evidence: dict) -> str | None:
    path = run / "gpu.jsonl"
    if not path.is_file():
        return None
    _track(path, evidence)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("name"):
                    return str(row["name"])
    return None


def _load_run(
    run: Path,
    *,
    panel: str,
    dataset: str,
    seed: int,
    condition: str,
    version: str,
    origin: str,
    evidence: dict,
    expected_summary: dict | None = None,
) -> dict:
    summary = _read(run / "run_summary.json", evidence)
    config = _read(run / "config.json", evidence)
    manifest = _read(run / "data_manifest.json", evidence)
    identity = _read(run / "model_identity.json", evidence)
    environment = _read(run / "environment.json", evidence)
    if expected_summary is not None:
        _require(summary == expected_summary, f"Batch and individual summaries differ: {run}")
    _require(summary["status"] in {"completed", "completed_with_errors"}, f"Incomplete evaluation: {run}")
    _require(
        summary["dataset"] == config["data"]["dataset"] == manifest["dataset"] == dataset,
        "Evaluation dataset differs",
    )
    _require(
        summary["split"] == "test" and config["experiment"]["allow_test"] is True,
        "Only completed frozen test evaluations belong in this table",
    )
    _require(config["experiment"]["seed"] == seed, "Evaluation seed differs")
    expected_condition = "ablation" if condition == "lexical_only" else condition
    _require(
        summary["condition"] == config["experiment"]["condition"] == expected_condition,
        "Evaluation condition differs",
    )
    expected_selector = condition if condition in _SELECTORS else "original"
    _require(config["evolution"]["selector"] == expected_selector, "Evaluation selector differs")
    count = _COUNTS[dataset]
    entry = manifest["splits"]["test"]
    identifiers = entry["ids"]
    _require(
        summary["n"] == entry["count"] == len(identifiers) == len(set(identifiers)) == count,
        "Wrong or duplicate fixed test IDs",
    )
    rows = _prediction_metadata(run, evidence)
    actual_ids = [row["id"] for row in rows]
    _require(
        len(rows) == len(set(actual_ids)) == count and set(actual_ids) == set(identifiers),
        "Prediction coverage differs from fixed test IDs",
    )
    skill = run / "skills/evaluated.md"
    _track(skill, evidence)
    skill_sha = evidence[str(skill.resolve())]
    for row in rows:
        _require(
            row["split"] == "test"
            and row["condition"] == expected_condition
            and row["skill_id"] == skill_sha,
            "Prediction skill or scope differs",
        )
        _require(
            row["em"] in (0, 1) and _number(row["f1"]) and 0 <= row["f1"] <= 1,
            "Invalid recorded prediction scores",
        )
    _require(
        all(
            math.isclose(mean(row[key] for row in rows), summary[key], abs_tol=1e-10) for key in ("em", "f1")
        ),
        "Summary differs from recorded prediction score means",
    )
    _require(bool(identity.get("fingerprint_sha256")), "Missing archived model fingerprint")
    usage = summary["usage"]
    for key in _USAGE_FIELDS:
        value = usage.get(key)
        _require(
            value is None or (isinstance(value, int) and not isinstance(value, bool) and value >= 0),
            f"Invalid usage field: {key}",
        )
    budget = config["budget"]
    if usage.get("calls") is not None:
        _require(usage["calls"] <= budget["max_calls"], "Recorded call budget exceeded")
    if usage.get("charged_completion_tokens") is not None:
        _require(
            usage["charged_completion_tokens"] <= budget["max_completion_tokens"],
            "Recorded token budget exceeded",
        )
    complete_usage = usage.get("usage_complete") is True and all(
        usage.get(key) is not None for key in _USAGE_FIELDS
    )
    if usage.get("usage_complete") is True:
        _require(
            complete_usage and usage["unknown_usage_calls"] == usage["pending_calls"] == 0,
            "Usage completeness contradicts missing/unknown counts",
        )
    latencies = [row["latency_s"] for row in rows]
    mean_latency = mean(latencies) if all(_number(value) and value >= 0 for value in latencies) else None
    request_seconds = usage.get("sum_call_latency_s")
    calls = usage.get("calls")
    mean_request = request_seconds / calls if _number(request_seconds) and calls else None
    decoder = {
        key: value
        for key, value in config["model"].items()
        if key not in {"local_path", "base_url", "api_key_env"}
    }
    row = {
        "panel": panel,
        "dataset": dataset,
        "seed": seed,
        "condition": condition,
        "selector": config["evolution"]["selector"],
        "method_version": version,
        "record_origin": origin,
        "source_run": _display(run),
        "n": count,
        "em_percent": 100 * summary["em"],
        "f1_percent": 100 * summary["f1"],
        "mean_question_latency_s": mean_latency,
        "mean_metered_request_latency_s": mean_request,
        "gpu_name": _hardware(run, evidence),
        "python_version": environment.get("python", "").split(" ")[0] or None,
        "torch_version": environment.get("packages", {}).get("torch"),
        "transformers_version": environment.get("packages", {}).get("transformers"),
        "selected_skill_sha256": skill_sha,
        "usage_complete": complete_usage,
        "call_limit": budget["max_calls"],
        "output_token_limit": budget["max_completion_tokens"],
        **{key: usage.get(key) for key in _USAGE_FIELDS},
        "_run_key": str(run.resolve()),
        "_scores": {item["id"]: item for item in rows},
        "_test_ids": sorted(identifiers),
        "_test_sha": entry["sha256"],
        "_decoder": decoder,
        "_budget": budget,
        "_model": {
            key: identity.get(key)
            for key in ("fingerprint_sha256", "precision", "attention_implementation", "device", "backend")
        },
    }
    return row


def _initialization(run: Path, evidence: dict) -> dict[str, str]:
    config = _read(run / "config.json", evidence)
    files = sorted((run / "skills").glob("g0000*.md"))
    _require(len(files) == config["evolution"]["population_size"], "Missing initialization evidence")
    for path in files:
        _track(path, evidence)
    return {path.stem: evidence[str(path.resolve())] for path in files}


def _validate_nodes(rows: list[dict]) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["panel"], row["dataset"]].append(row)
    for (panel, dataset), group in groups.items():
        first = group[0]
        for row in group:
            _require(
                row["_test_ids"] == first["_test_ids"] and row["_test_sha"] == first["_test_sha"],
                f"Fixed test IDs differ in {panel}/{dataset}",
            )
            _require(row["_model"] == first["_model"], f"Model identity differs in {panel}/{dataset}")
            _require(row["_decoder"] == first["_decoder"], f"Decoder/limits differ in {panel}/{dataset}")
            _require(row["_budget"] == first["_budget"], f"Call/token budgets differ in {panel}/{dataset}")


def _paired(rows: list[dict]) -> list[dict]:
    groups = defaultdict(dict)
    for row in rows:
        if row["panel"] != "historical-ablation-supplement":
            groups[row["panel"], row["dataset"], row["seed"]][row["condition"]] = row
    output = []
    for (panel, dataset, seed), group in groups.items():
        original = group["original"]
        for condition, row in group.items():
            if condition == "original":
                continue
            baseline, actual = original["_scores"], row["_scores"]
            _require(baseline.keys() == actual.keys(), "Paired IDs differ")
            output.append(
                {
                    "panel": panel,
                    "dataset": dataset,
                    "seed": seed,
                    "condition": condition,
                    "n": row["n"],
                    "delta_em_pp": row["em_percent"] - original["em_percent"],
                    "delta_f1_pp": row["f1_percent"] - original["f1_percent"],
                    "gained_ids": [key for key in actual if actual[key]["em"] > baseline[key]["em"]],
                    "lost_ids": [key for key in actual if actual[key]["em"] < baseline[key]["em"]],
                    "hardware_equal": row["gpu_name"] == original["gpu_name"],
                    "same_selected_skill": row["selected_skill_sha256"] == original["selected_skill_sha256"],
                }
            )
    return output


def _aggregate(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["panel"], row["dataset"], row["condition"], row["method_version"]].append(row)
    output = []
    for (panel, dataset, condition, version), group in sorted(groups.items()):
        record = {
            "panel": panel,
            "dataset": dataset,
            "condition": condition,
            "method_version": version,
            "seeds": ",".join(str(row["seed"]) for row in group),
            "seed_count": len(group),
            "n_per_seed": group[0]["n"],
            "unique_test_ids": len(set().union(*(set(row["_test_ids"]) for row in group))),
            "gpu_names": "; ".join(sorted({row["gpu_name"] or "unknown" for row in group})),
        }
        for key in ("em_percent", "f1_percent"):
            values = [row[key] for row in group]
            record[key + "_mean"] = mean(values)
            record[key + "_sample_sd"] = stdev(values) if len(values) > 1 else None
        output.append(record)
    return output


def _same_skill_groups(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        if row["panel"] == "selector-test":
            groups[row["dataset"], row["seed"], row["selected_skill_sha256"]].append(row)
    return [
        {
            "dataset": dataset,
            "seed": seed,
            "sha256": checksum,
            "conditions": [row["condition"] for row in group],
            "evaluations": [
                {
                    key: row[key]
                    for key in (
                        "condition",
                        "gpu_name",
                        "method_version",
                        "em_percent",
                        "f1_percent",
                        "source_run",
                    )
                }
                for row in group
            ],
            "interpretation": "Equal skill bytes have separate evaluations across runtimes and batches.",
        }
        for (dataset, seed, checksum), group in groups.items()
        if len(group) > 1
    ]


def _costs(
    rows: list[dict], *, scope: str = "Distinct source runs are counted once."
) -> tuple[list[dict], dict]:
    unique = {}
    columns = (
        "source_run",
        "record_origin",
        "gpu_name",
        "calls",
        "prompt_tokens",
        "completion_tokens",
        "unknown_usage_calls",
        "pending_calls",
        "failed_calls",
        "usage_complete",
    )
    for row in rows:
        record = {key: row[key] for key in columns}
        key = row["_run_key"]
        _require(key not in unique or unique[key] == record, "Conflicting accounting for a reused run")
        unique[key] = record
    totals = {}
    for origin in ("historical_cached_evaluation", "new_frozen_evaluation"):
        selected = [record for record in unique.values() if record["record_origin"] == origin]
        totals[origin] = {"unique_runs": len(selected)}
        for key in _USAGE_FIELDS:
            values = [record[key] for record in selected]
            totals[origin][key] = sum(values) if all(value is not None for value in values) else None
    totals["scope"] = scope
    totals["whole_project_gpu_hours"] = None
    totals["planning_cap_gpu_hours"] = 40
    totals["whole_project_allocation_status"] = "unknown"
    return list(unique.values()), totals


def _collect(reproduction: Path, exploration: Path, selector_batch: Path, evidence: dict) -> tuple:
    latest = _read(selector_batch / "summary.json", evidence)
    _require(
        latest["status"] in {"completed", "completed_with_errors"}
        and latest.get("temporary_server_stopped") is True,
        "Selector batch is incomplete",
    )
    _require(
        len(latest["runs"]) == 4
        and latest["seeds"] == [1, 2]
        and set(latest["selectors"]) == {"improved", "lexical_only"},
        "Unexpected selector batch scope",
    )
    plan = _read(selector_batch / "plan.json", evidence)
    jobs = {job["name"]: job for job in plan["jobs"]}
    _require(
        set(jobs)
        == {f"seed-{seed}-{selector}" for seed in (1, 2) for selector in ("improved", "lexical_only")},
        "Unexpected frozen test jobs",
    )
    rows, initialization, development = [], [], []
    frozen = _read(exploration / "member-b-nov27/frozen.json", evidence)
    for dataset in ("searchqa", "hotpotqa"):
        parent = reproduction / "linux-transformers" / f"heldout-{dataset}"
        batch = _one(parent.glob("*/summary.json"), f"A {dataset} frozen batch").parent
        summary = _read(batch / "summary.json", evidence)
        _require(summary["status"] == "completed", "A source batch is incomplete")
        development_batch = _legacy(summary["source_batch"], reproduction)
        dev_summary = _read(development_batch / "summary.json", evidence)
        for seed in (42, 127):
            for entry in dev_summary["runs"]:
                if entry["seed"] == seed and entry.get("dataset", dataset) == dataset:
                    condition = entry["condition"]
                    source = (
                        development_batch
                        / "runs"
                        / f"seed-{seed}"
                        / dataset
                        / condition
                        / Path(entry["path"].replace("\\", "/")).name
                    )
                    phase = "evolution_including_initialization" if condition == "original" else "validation"
                    development.append(
                        {"run": source, "panel": "historical-main", "condition": condition, "phase": phase}
                    )
            for condition in _MAIN_CONDITIONS:
                if condition == "improved":
                    matches = [entry for entry in frozen if entry["key"] == f"{dataset}-{seed}-improved"]
                    _require(len(matches) == 1, "Missing B frozen skill record")
                    selected = matches[0]
                    run = _one(
                        (exploration / "member-b-nov27/test" / selected["key"]).glob("*/run_summary.json"),
                        "B main test run",
                    ).parent
                    original = _legacy(selected["skill"], exploration)
                    _track(original, evidence)
                    _require(
                        evidence[str(original.resolve())] == selected["sha256"],
                        "B frozen source skill differs",
                    )
                    b_initial = _initialization(original.parents[1], evidence)
                    row = _load_run(
                        run,
                        panel="historical-main",
                        dataset=dataset,
                        seed=seed,
                        condition=condition,
                        version="member-b-nov27",
                        origin="historical_cached_evaluation",
                        evidence=evidence,
                    )
                    _require(row["selected_skill_sha256"] == selected["sha256"], "B evaluated skill differs")
                else:
                    entry = next(
                        item
                        for item in summary["runs"]
                        if item["seed"] == seed and item["condition"] == condition
                    )
                    run = (
                        batch
                        / "runs"
                        / f"seed-{seed}"
                        / condition
                        / Path(entry["path"].replace("\\", "/")).name
                    )
                    row = _load_run(
                        run,
                        panel="historical-main",
                        dataset=dataset,
                        seed=seed,
                        condition=condition,
                        version="member-a-linux",
                        origin="historical_cached_evaluation",
                        evidence=evidence,
                        expected_summary=entry["summary"],
                    )
                    if condition == "original":
                        entry = next(
                            item
                            for item in dev_summary["runs"]
                            if item["seed"] == seed
                            and item["condition"] == "original"
                            and item.get("dataset", dataset) == dataset
                        )
                        source = (
                            development_batch
                            / "runs"
                            / f"seed-{seed}"
                            / dataset
                            / "original"
                            / Path(entry["path"].replace("\\", "/")).name
                        )
                        a_initial = _initialization(source, evidence)
                rows.append(row)
            initialization.append(
                {
                    "panel": "historical-main",
                    "dataset": dataset,
                    "seed": seed,
                    "member_a_initialization": a_initial,
                    "member_b_initialization": b_initial,
                    "matched_candidates": [key for key in a_initial if a_initial[key] == b_initial.get(key)],
                    "different_candidates": [
                        key for key in a_initial if a_initial[key] != b_initial.get(key)
                    ],
                    "interpretation": "Initialization and hardware differ across A and B.",
                }
            )
            supplement = _one(
                (exploration / "member-b-nov27/test" / f"{dataset}-{seed}-ablation").glob(
                    "*/run_summary.json"
                ),
                "Historical type-only test",
            ).parent
            rows.append(
                _load_run(
                    supplement,
                    panel="historical-ablation-supplement",
                    dataset=dataset,
                    seed=seed,
                    condition="ablation",
                    version="member-b-nov27",
                    origin="historical_cached_evaluation",
                    evidence=evidence,
                )
            )
    wanted = {
        f"{dataset}-{seed}-{condition}"
        for dataset in ("searchqa", "hotpotqa")
        for seed in (42, 127)
        for condition in ("improved", "ablation")
    }
    for entry in frozen:
        if entry["key"] in wanted:
            source = _legacy(entry["skill"], exploration).parents[1]
            development.append(
                {
                    "run": source,
                    "panel": "historical-main",
                    "condition": entry["key"],
                    "phase": "evolution_including_initialization",
                }
            )
            selected_val = _one(
                (source.parent.parent / "selected_val").glob("*/run_summary.json"),
                "B independent development validation",
            ).parent
            development.append(
                {
                    "run": selected_val,
                    "panel": "historical-main",
                    "condition": entry["key"],
                    "phase": "validation",
                }
            )
    old = exploration / "searchqa-seed-replication-1130"
    old_results, old_freeze = _read(old / "results.json", evidence), _read(old / "freeze.json", evidence)
    for seed in (1, 2):
        initial = []
        for selector in _SELECTORS:
            name = f"seed-{seed}-{selector}"
            if selector in {"original", "ablation"}:
                entry = old_results["test"][name]
                run = old / name / "test" / Path(entry["path"].replace("\\", "/")).name
                source = old / name / "evolution" / Path(old_freeze["selected"][name]["evolution"]).name
                version, origin = "searchqa-seed-replication-1130", "historical_cached_evaluation"
            else:
                entry = next(item for item in latest["runs"] if item["name"] == name)
                _require(
                    entry["status"] in {"completed", "completed_with_errors"}, "Incomplete selector result"
                )
                run = selector_batch / "runs" / name / Path(entry["path"]).name
                recorded = Path(jobs[name]["source_skill"].replace("\\", "/"))
                source = (
                    exploration
                    / "searchqa-dev-ablation-dec02"
                    / name
                    / "evolution"
                    / recorded.parents[1].name
                )
                version, origin = "searchqa-dev-ablation-dec02", "new_frozen_evaluation"
            row = _load_run(
                run,
                panel="selector-test",
                dataset="searchqa",
                seed=seed,
                condition=selector,
                version=version,
                origin=origin,
                evidence=evidence,
                expected_summary=entry.get("summary"),
            )
            rows.append(row)
            initial.append(_initialization(source, evidence))
        _require(all(value == initial[0] for value in initial), "Selector panel initializations differ")
    return rows, initialization, development


def _development_costs(exploration: Path, descriptors: list[dict], evidence: dict) -> list[dict]:
    audit = _read(exploration / "summary/development-audit/audit-results.json", evidence)
    _require(audit["status"] == "passed" and len(audit["groups"]) == 8, "Complete P1 audit is required")
    descriptors = list(descriptors)
    for name, group in audit["groups"].items():
        for phase, run in group["runs"].items():
            descriptors.append(
                {
                    "run": Path(run),
                    "panel": "selector-test",
                    "condition": name,
                    "phase": "evolution_including_initialization" if phase == "evolution" else "validation",
                    "verified_usage": group["checks"][phase + "_ledger"]["usage"],
                }
            )
    unique = {}
    for descriptor in descriptors:
        run = descriptor["run"].resolve()
        summary = _read(run / "run_summary.json", evidence)
        config = _read(run / "config.json", evidence)
        usage = summary["usage"]
        _require(
            summary["status"] in {"completed", "completed_with_errors"}, "Incomplete development cost source"
        )
        if "verified_usage" in descriptor:
            _require(usage == descriptor["verified_usage"], "P1 audited usage differs from its source")
        record = {
            "panel": descriptor["panel"],
            "dataset": config["data"]["dataset"],
            "seed": config["experiment"]["seed"],
            "condition": descriptor["condition"],
            "selector": config["evolution"]["selector"],
            "phase": descriptor["phase"],
            "status": summary["status"],
            "source_run": _display(run),
            "record_origin": "historical_cached_evaluation",
            "gpu_name": _hardware(run, evidence),
            **{key: usage.get(key) for key in _USAGE_FIELDS},
            "optimizer_calls": usage.get("by_role", {}).get("optimizer", {}).get("calls"),
            "target_calls": usage.get("by_role", {}).get("target", {}).get("calls"),
            "sum_call_latency_s": usage.get("sum_call_latency_s"),
            "usage_complete": usage.get("usage_complete") is True,
            "_run_key": str(run),
        }
        _require(
            record["calls"] is None or record["calls"] <= config["budget"]["max_calls"],
            "Development call limit exceeded",
        )
        charged = usage.get("charged_completion_tokens")
        _require(
            charged is None or charged <= config["budget"]["max_completion_tokens"],
            "Development token limit exceeded",
        )
        if str(run) not in unique:
            unique[str(run)] = record
        else:
            _require(
                all(unique[str(run)][key] == record[key] for key in _USAGE_FIELDS),
                "Conflicting development accounting for reused run",
            )
    return list(unique.values())


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_research(selector_batch: str | Path, config_path: str | Path = "config.yaml") -> Path:
    """Validate recorded result metadata and create a new immutable report."""
    reproduction = resolve_path(load_config(config_path)["experiment"]["output_root"])
    exploration = resolve_path(load_config(config_path, presets=["exploration"])["experiment"]["output_root"])
    selector_batch = resolve_path(selector_batch)
    _require(
        (selector_batch / "summary.json").is_file(), "Selector batch is incomplete: summary.json is missing"
    )
    evidence = {}
    rows, initialization, development = _collect(reproduction, exploration, selector_batch, evidence)
    _validate_nodes(rows)
    aggregates, paired = _aggregate(rows), _paired(rows)
    same_skills = _same_skill_groups(rows)
    costs, test_totals = _costs(
        rows, scope="Selected held-out panel runs. Cached historical evaluations are charged once."
    )
    development_costs = _development_costs(exploration, development, evidence)
    _, development_totals = _costs(
        development_costs,
        scope="Selected initialization/evolution and validation runs, including the eight P1 groups.",
    )
    _, combined_totals = _costs(
        [*rows, *development_costs],
        scope="Union of listed test and development runs, deduplicated by physical source path.",
    )
    totals = {
        "test_runs": test_totals,
        "development_runs": development_totals,
        "combined_unique_runs": combined_totals,
        "coverage": "Selected panel runs and P1 eight-group development evidence. "
        "Other seeds, failed attempts and extra panels require the linked full audits.",
    }
    supplements = []
    for relative in ("searchqa-fresh200-dec01/results.json", "searchqa-seed-replication-1130/results.json"):
        path = exploration / relative
        _track(path, evidence)
        supplements.append({"source": _display(path), "sha256": evidence[str(path.resolve())]})
    for filename, checksum in evidence.items():
        _require(file_sha256(Path(filename)) == checksum, f"Source changed during summarization: {filename}")
    public_rows = [{key: value for key, value in row.items() if not key.startswith("_")} for row in rows]
    report = RunStore(exploration / "reports/research-summary")
    report.save_json(
        "research-summary.json",
        {
            "status": "complete",
            "scope": "Two fixed historical/frozen-test panels with a historical ablation supplement",
            "metric_units": {
                "em_percent": "percent",
                "f1_percent": "percent",
                "delta_em_pp": "percentage points",
                "delta_f1_pp": "percentage points",
                "latency": "seconds per question/request",
            },
            "source_preservation": {"status": "passed", "files": len(evidence)},
            "metric_verification": "EM/F1 means and fixed IDs checked from score metadata.",
            "runs": public_rows,
            "aggregate": aggregates,
            "paired": paired,
            "same_selected_skill_groups": same_skills,
            "initialization_comparisons": initialization,
            "cost_totals": totals,
            "supplementary_sources": supplements,
            "limitations": [
                "Seeds reuse fixed questions. Unique sample size follows the ID set.",
                "Historical A/B initialization differs. Comparisons describe recorded setups.",
                "Hardware/runtime differs between RTX 5090, historical A800 and new A30 evaluations.",
                "Equal skill hashes identify separate evaluations of one skill across batches.",
                "Costs cover distinct table runs. Full-project GPU hours and 40-hour compliance are unknown.",
            ],
        },
    )
    report.save_json("source-sha256.json", evidence)
    _write_csv(report.path / "per-seed.csv", public_rows)
    _write_csv(report.path / "aggregate.csv", aggregates)
    _write_csv(report.path / "cost-by-run.csv", costs)
    _write_csv(
        report.path / "development-cost-by-run.csv",
        [{key: value for key, value in row.items() if not key.startswith("_")} for row in development_costs],
    )
    content = [
        "# 统一研究结果",
        "",
        "EM、F1 使用百分数，差值使用百分点。每个种子复用相同固定测试题，均值按种子汇总。",
        "历史 A/B 初始化与硬件不同。最新四策略的缓存对照来自 A800，新评估来自 A30，耗时按硬件查看。",
        "同 SHA 的技能对应相同技能本体，其跨批次差异需结合评估运行环境解释。",
        "",
        "| 面板 | 数据集 | seed | 条件 | EM % | F1 % | 秒/题 | GPU |",
        "|---|---|---:|---|---:|---:|---:|---|",
    ]
    for row in public_rows:
        latency = row["mean_question_latency_s"]
        latency_text = f"{latency:.3f}" if latency is not None else "unknown"
        content.append(
            f"| {row['panel']} | {row['dataset']} | {row['seed']} | {row['condition']} | "
            f"{row['em_percent']:.2f} | {row['f1_percent']:.2f} | "
            f"{latency_text} | {row['gpu_name'] or 'unknown'} |"
        )
    content.extend(
        [
            "",
            "逐种子指标、均值与样本标准差、同技能关系、配对题 ID、来源与 SHA 在同目录 CSV/JSON。",
            "历史额外测试入口在 JSON 的 supplementary_sources 中保留。",
            "费用按唯一运行去重，历史费用与本批新增评估分别汇总。全组 GPU 小时目前未知，40 小时为规划上限。",
        ]
    )
    content.extend(["", "相同选定技能的独立评估关系如下。", ""])
    for group in same_skills:
        values = ", ".join(
            f"{row['condition']} ({row['gpu_name'] or 'unknown'}: "
            f"EM {row['em_percent']:.2f}%, F1 {row['f1_percent']:.2f}%)"
            for row in group["evaluations"]
        )
        content.append(f"- seed {group['seed']}，技能 SHA {group['sha256']}，{values}。")
    content.append("")
    content.append(
        "开发成本见 development-cost-by-run.csv，覆盖八组 P1 开发与已定位的 A/B 主比较开发运行。"
        "验证与进化阶段分别标注，历史失败尝试和额外面板的全量成本仍需结合原审计台账。"
    )
    report.save_text("report.md", "\n".join(content) + "\n")
    return report.path
