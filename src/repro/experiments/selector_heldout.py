"""Evaluate four frozen SearchQA selector skills on the original fixed test IDs."""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from repro.artifacts.fingerprints import file_sha256
from repro.artifacts.model_identity import capture_model_identity
from repro.artifacts.provenance import environment_snapshot, source_snapshot
from repro.artifacts.store import RunStore
from repro.config import load_config, resolve_path, validate_config
from repro.datasets.manifests import verify_manifest, verify_manifest_reference
from repro.experiments.baselines import run_baseline
from repro.serving.lifecycle import managed_transformers_server

SEEDS = (1, 2)
SELECTORS = ("improved", "lexical_only")
_LOCAL_MODEL_FIELDS = ("local_path", "base_url", "api_key_env")
_IDENTITY_FIELDS = ("fingerprint_sha256", "precision", "attention_implementation", "device")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _source_run(batch: Path, group: str, phase: str, recorded_path: str) -> Path:
    name = Path(recorded_path.replace("\\", "/")).name
    run = (batch / group / phase / name).resolve()
    _require(run.parent == (batch / group / phase).resolve(), "Invalid archived run location")
    _require(run.is_dir(), f"Missing archived development run: {run}")
    return run


def load_selector_heldout_plan(
    config_path: str | Path = "config.yaml", source_batch: str | Path | None = None
) -> dict[str, Any]:
    """Validate file/model identities without starting a server or making requests."""
    current = load_config(config_path, presets=["course", "searchqa.course", "exploration"])
    output_root = resolve_path(current["experiment"]["output_root"])
    batch = (
        resolve_path(source_batch)
        if source_batch is not None
        else output_root / "searchqa-dev-ablation-dec02"
    )
    results = _read(batch / "results.json")["development"]
    data_root = resolve_path(current["data"]["split_dir"])
    manifest = verify_manifest(data_root)
    verify_manifest_reference(manifest, resolve_path(current["data"]["manifest"]))
    _require(
        manifest["dataset"] == "searchqa" and manifest["synthetic"] is False, "Real SearchQA is required"
    )
    _require(
        {name: entry["count"] for name, entry in manifest["splits"].items()}
        == {"train": 100, "val": 30, "test": 50},
        "Original fixed 100/30/50 partitions are required",
    )
    test_ids = manifest["splits"]["test"]["ids"]
    _require(len(test_ids) == len(set(test_ids)) == 50, "Exactly 50 unique fixed test IDs are required")
    source_evidence = {str(batch / "results.json"): file_sha256(batch / "results.json")}
    jobs, identities = [], []
    for seed in SEEDS:
        for selector in SELECTORS:
            group = f"seed-{seed}-{selector}"
            entry = results[group]
            runs = {
                phase: _source_run(batch, group, phase, entry[phase]) for phase in ("evolution", "validation")
            }
            config = _read(runs["validation"] / "config.json")
            development = _read(runs["evolution"] / "run_summary.json")
            validation = _read(runs["validation"] / "run_summary.json")
            condition = "ablation" if selector == "lexical_only" else "improved"
            _require(
                config["data"]["dataset"] == "searchqa" and config["model"]["backend"] == "transformers",
                "Unsupported archived model or dataset",
            )
            _require(
                config["experiment"]["seed"] == seed and config["experiment"]["allow_test"] is False,
                "Wrong source seed or test-enabled source",
            )
            _require(
                config["experiment"]["condition"] == condition
                and config["evolution"]["selector"] == selector,
                "Wrong archived selector",
            )
            _require(
                development["status"] == validation["status"] == "completed", "Incomplete development source"
            )
            _require(
                validation["split"] == "val" and validation["n"] == 30,
                "Independent 30-example validation source is required",
            )
            for run in runs.values():
                _require(
                    _read(run / "data_manifest.json") == manifest, "Source and current data identities differ"
                )
                identities.append(_read(run / "model_identity.json"))
                for filename in (
                    "config.json",
                    "run_summary.json",
                    "source.json",
                    "data_manifest.json",
                    "model_identity.json",
                ):
                    source_evidence[str(run / filename)] = file_sha256(run / filename)
            skill = runs["evolution"] / "upstream/best_skill.md"
            content = skill.read_bytes()
            checksum = hashlib.sha256(content).hexdigest()
            _require(
                entry["selected_skill"] == checksum, "Selected source skill differs from development index"
            )
            _require(
                file_sha256(runs["validation"] / "skills/evaluated.md") == checksum,
                "Independent validation used another skill",
            )
            receipts = [
                json.loads(line)
                for line in (runs["validation"] / "skills.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            _require(
                any(row["skill_id"] == "evaluated" and row["sha256"] == checksum for row in receipts),
                "Selected validation skill receipt differs",
            )
            source_evidence[str(skill)] = checksum
            for filename in ("skills/evaluated.md", "skills.jsonl"):
                source_evidence[str(runs["validation"] / filename)] = file_sha256(
                    runs["validation"] / filename
                )
            for field in _LOCAL_MODEL_FIELDS:
                config["model"][field] = current["model"][field]
            config["data"].update(split_dir=str(data_root), manifest=current["data"]["manifest"])
            config["experiment"].update(allow_test=True, output_root=str(output_root))
            validate_config(config)
            jobs.append(
                {
                    "name": group,
                    "seed": seed,
                    "selector": selector,
                    "config": config,
                    "source_skill": str(skill),
                    "skill_sha256": checksum,
                    "skill_bytes": content,
                    "selected_id": development["best"]["id"],
                }
            )
    _require(all(identity == identities[0] for identity in identities), "Historical model identities differ")
    first = jobs[0]["config"]
    for job in jobs:
        _require(job["config"]["model"] == first["model"], "Source decoder settings differ")
        _require(job["config"]["budget"] == first["budget"], "Source budgets differ")
    current_identity = capture_model_identity(first["model"], synthetic=False)
    _require(
        bool(current_identity.get("fingerprint_sha256")), "A complete local model fingerprint is required"
    )
    _require(
        all(current_identity.get(key) == identities[0].get(key) for key in _IDENTITY_FIELDS),
        "Local model fingerprint or inference mode differs from historical development",
    )
    return {
        "source_batch": batch,
        "data_root": data_root,
        "manifest": manifest,
        "jobs": jobs,
        "output_root": output_root,
        "model_identity": current_identity,
        "historical_model_identity": identities[0],
        "source_evidence": source_evidence,
    }


def _verify_sources(evidence: dict[str, str]) -> None:
    for filename, checksum in evidence.items():
        _require(file_sha256(Path(filename)) == checksum, f"Frozen source evidence changed: {filename}")


def _freeze_inputs(store: RunStore, plan: dict[str, Any]) -> tuple[list[dict], dict[str, str]]:
    _verify_sources(plan["source_evidence"])
    data_root = store.path / "frozen/data"
    data_root.mkdir(parents=True)
    checksums = {}
    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "split_manifest.json"):
        target = data_root / name
        with target.open("xb") as stream:
            stream.write((plan["data_root"] / name).read_bytes())
        checksums[target.relative_to(store.path).as_posix()] = file_sha256(target)
    _require(verify_manifest(data_root) == plan["manifest"], "Data changed while freezing the test inputs")
    jobs = []
    for job in plan["jobs"]:
        skill = store.path / "frozen/skills" / f"{job['name']}.md"
        skill.parent.mkdir(parents=True, exist_ok=True)
        with skill.open("xb") as stream:
            stream.write(job["skill_bytes"])
        _require(file_sha256(skill) == job["skill_sha256"], "Skill changed while freezing the test inputs")
        checksums[skill.relative_to(store.path).as_posix()] = job["skill_sha256"]
        config = deepcopy(job["config"])
        config["data"].update(split_dir=str(data_root), manifest=str(data_root / "split_manifest.json"))
        config["experiment"]["output_root"] = str(store.path / "runs" / job["name"])
        jobs.append(
            {key: value for key, value in job.items() if key not in {"skill_bytes", "config"}}
            | {"config": config, "skill": str(skill)}
        )
    return jobs, checksums


def _verify_result(path: Path, job: dict, plan: dict) -> dict:
    summary = _read(path / "run_summary.json")
    _require(summary["status"] in {"completed", "completed_with_errors"}, "Held-out run did not complete")
    _require(
        summary["n"] == 50 and summary["split"] == "test" and summary["dataset"] == "searchqa",
        "Held-out result has the wrong scope",
    )
    predictions = [
        json.loads(line)
        for line in (path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    identifiers = [row["id"] for row in predictions]
    _require(
        len(identifiers) == len(set(identifiers)) == 50
        and set(identifiers) == set(plan["manifest"]["splits"]["test"]["ids"]),
        "Held-out predictions do not cover the fixed 50 IDs",
    )
    _require(
        all(
            row["split"] == "test"
            and row["condition"] == job["config"]["experiment"]["condition"]
            and row["skill_id"] == job["skill_sha256"]
            for row in predictions
        ),
        "Predictions do not use the frozen selector skill",
    )
    _require(
        file_sha256(path / "skills/evaluated.md") == job["skill_sha256"],
        "Evaluated skill differs from its frozen copy",
    )
    identity = _read(path / "model_identity.json")
    _require(
        all(identity.get(key) == plan["model_identity"].get(key) for key in _IDENTITY_FIELDS),
        "Evaluated model differs from the frozen preflight identity",
    )
    _require(
        _read(path / "data_manifest.json") == plan["manifest"], "Evaluated data differs from the frozen IDs"
    )
    return summary


def run_selector_heldout(
    config_path: str | Path = "config.yaml", source_batch: str | Path | None = None
) -> Path:
    """Create a new four-run test batch using one owned service and frozen skills."""
    plan = load_selector_heldout_plan(config_path, source_batch)
    store = RunStore(plan["output_root"] / "selector-heldout")
    scope = {
        "purpose": "member_b_frozen_selector_heldout",
        "dataset": "searchqa",
        "split": "test",
        "seeds": list(SEEDS),
        "selectors": list(SELECTORS),
        "n_per_run": 50,
        "total_questions": 200,
        "optimization_allowed": False,
        "test_feedback_to_method_development_allowed": False,
        "source_batch": str(plan["source_batch"]),
        "comparison_note": "New frozen-skill tests use the recorded current hardware; historical controls "
        "retain their original hardware and runtime.",
    }
    store.save_snapshot(
        [job["config"] for job in plan["jobs"]], environment_snapshot(offline=False), source_snapshot()
    )
    store.save_json("scope.json", scope)
    store.save_json("source_evidence.json", plan["source_evidence"])
    store.save_json("model_identity.json", plan["model_identity"])
    results, error, server_stopped = [], None, None
    started = time.monotonic()
    try:
        jobs, frozen_files = _freeze_inputs(store, plan)
        store.save_json("plan.json", {"jobs": jobs})
        store.save_json(
            "freeze.json",
            {"files_sha256": frozen_files, "test_ids": plan["manifest"]["splits"]["test"]["ids"], **scope},
        )
        with managed_transformers_server(jobs[0]["config"]["model"], store.path / "server") as command:
            store.save_json("server_command.json", {"argv": command})
            for job in jobs:
                result = {"name": job["name"], "seed": job["seed"], "selector": job["selector"]}
                try:
                    _verify_sources(plan["source_evidence"])
                    for relative, checksum in frozen_files.items():
                        _require(
                            file_sha256(store.path / relative) == checksum, "Frozen evaluation input changed"
                        )
                    store.record_event("selector_test_started", **result)
                    path = run_baseline(deepcopy(job["config"]), split="test", saved_skill=Path(job["skill"]))
                    summary = _verify_result(path, job, plan)
                    result.update(path=str(path), status=summary["status"], summary=summary)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    result.update(status="failed", error=error)
                    candidates = sorted(
                        Path(job["config"]["experiment"]["output_root"]).glob("*/run_summary.json")
                    )
                    if candidates:
                        result["path"] = str(candidates[-1].parent)
                results.append(result)
                store.record_event("selector_test_finished", **result)
                if error:
                    break
        server_stopped = True
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        complete = (
            server_stopped
            and len(results) == 4
            and all(row["status"] in {"completed", "completed_with_errors"} for row in results)
        )
        warnings = any(row["status"] == "completed_with_errors" for row in results)
        status = ("completed_with_errors" if warnings else "completed") if complete else "incomplete"
        store.save_json(
            "summary.json",
            {
                **scope,
                "status": status,
                "runs": results,
                "elapsed_s": time.monotonic() - started,
                "error": error,
                "temporary_server_stopped": server_stopped,
            },
        )
    return store.path
