"""Synthetic file fixtures check frozen selector-test boundaries without a model."""

import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pytest

from repro.artifacts.fingerprints import file_sha256
from repro.artifacts.store import RunStore
from repro.config import load_config
from repro.contracts import QAExample
from repro.datasets.manifests import freeze_splits
from repro.experiments import selector_heldout


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _source(tmp_path, monkeypatch):
    data = tmp_path / "data"
    sizes = {"train": 100, "val": 30, "test": 50}
    examples = {
        split: [QAExample(f"{split}-{index}", "searchqa", split, "q", "c", ("a",)) for index in range(count)]
        for split, count in sizes.items()
    }
    manifest = freeze_splits("searchqa", examples, data, sizes, course_limits=False)
    config = load_config("config.yaml", presets=["course", "searchqa.course", "exploration"])
    config["data"].update(split_dir=str(data), manifest=str(data / "split_manifest.json"))
    config["experiment"]["output_root"] = str(tmp_path / "reports")
    config["model"]["local_path"] = "historical-model"
    current = deepcopy(config)
    current["model"].update(local_path="current-local-model", temperature=0.99)
    monkeypatch.setattr(selector_heldout, "load_config", lambda *args, **kwargs: deepcopy(current))
    identity = {
        "fingerprint_sha256": "fixture-model",
        "precision": "bfloat16",
        "attention_implementation": "sdpa",
        "device": "cuda:0",
    }
    monkeypatch.setattr(
        selector_heldout, "capture_model_identity", lambda *args, **kwargs: deepcopy(identity)
    )
    batch = tmp_path / "source"
    results = {}
    for seed in selector_heldout.SEEDS:
        for selector in selector_heldout.SELECTORS:
            group = f"seed-{seed}-{selector}"
            cfg = deepcopy(config)
            cfg["experiment"].update(
                seed=seed,
                condition="ablation" if selector == "lexical_only" else "improved",
                allow_test=False,
            )
            cfg["evolution"]["selector"] = selector
            runs = {phase: batch / group / phase / "run" for phase in ("evolution", "validation")}
            for phase, run in runs.items():
                summary = (
                    {"status": "completed", "best": {"id": "selected"}}
                    if phase == "evolution"
                    else {"status": "completed", "split": "val", "n": 30}
                )
                for filename, value in (
                    ("config.json", cfg),
                    ("run_summary.json", summary),
                    ("source.json", {"fixture": True}),
                    ("data_manifest.json", manifest),
                    ("model_identity.json", identity),
                ):
                    _json(run / filename, value)
            content = f"frozen {seed} {selector}\n".encode()
            skill = runs["evolution"] / "upstream/best_skill.md"
            skill.parent.mkdir()
            skill.write_bytes(content)
            archived = runs["validation"] / "skills/evaluated.md"
            archived.parent.mkdir()
            archived.write_bytes(content)
            checksum = file_sha256(skill)
            (runs["validation"] / "skills.jsonl").write_text(
                json.dumps({"skill_id": "evaluated", "sha256": checksum}) + "\n", encoding="utf-8"
            )
            results[group] = {phase: str(run) for phase, run in runs.items()} | {"selected_skill": checksum}
    _json(batch / "results.json", {"development": results})
    return batch, manifest, identity, config


def test_preflight_freezes_four_skills_fifty_ids_and_original_decoder(tmp_path, monkeypatch):
    batch, manifest, _, config = _source(tmp_path, monkeypatch)
    monkeypatch.setattr(
        selector_heldout,
        "managed_transformers_server",
        lambda *args: pytest.fail("Preflight must not start a server"),
    )

    plan = selector_heldout.load_selector_heldout_plan("config.yaml", batch)

    assert len(plan["jobs"]) == 4
    assert plan["manifest"] == manifest
    assert len(plan["manifest"]["splits"]["test"]["ids"]) == 50
    for job in plan["jobs"]:
        assert job["config"]["experiment"]["allow_test"] is True
        assert job["config"]["model"]["temperature"] == config["model"]["temperature"]
        assert job["config"]["model"]["local_path"] == "current-local-model"
        source = Path(job["source_skill"]).parents[1] / "config.json"
        assert json.loads(source.read_text())["experiment"]["allow_test"] is False
        assert job["skill_sha256"] == file_sha256(Path(job["source_skill"]))


@pytest.mark.parametrize("changed", ["skill", "data", "model", "selector"])
def test_preflight_rejects_changed_frozen_inputs(tmp_path, monkeypatch, changed):
    batch, _, identity, _ = _source(tmp_path, monkeypatch)
    group = batch / "seed-1-improved"
    if changed == "skill":
        (group / "evolution/run/upstream/best_skill.md").write_bytes(b"changed skill")
    elif changed == "data":
        with (tmp_path / "data/test.jsonl").open("a") as stream:
            stream.write("\n")
    elif changed == "model":
        identity["fingerprint_sha256"] = "another-model"
    else:
        path = group / "validation/run/config.json"
        config = json.loads(path.read_text())
        config["evolution"]["selector"] = "original"
        _json(path, config)
    with pytest.raises(ValueError):
        selector_heldout.load_selector_heldout_plan("config.yaml", batch)


def test_snapshot_preserves_original_bytes_and_isolates_test_inputs(tmp_path, monkeypatch):
    batch, _, _, _ = _source(tmp_path, monkeypatch)
    plan = selector_heldout.load_selector_heldout_plan("config.yaml", batch)
    before = {path: file_sha256(path) for path in batch.rglob("*") if path.is_file()}
    store = RunStore(tmp_path / "frozen")

    jobs, frozen_files = selector_heldout._freeze_inputs(store, plan)

    assert len(jobs) == 4
    assert {path: file_sha256(path) for path in before} == before
    assert all(file_sha256(store.path / relative) == checksum for relative, checksum in frozen_files.items())
    for original, job in zip(plan["jobs"], jobs, strict=True):
        assert Path(job["skill"]).read_bytes() == original["skill_bytes"]
        assert Path(job["config"]["data"]["split_dir"]).is_relative_to(store.path)
        assert job["config"]["budget"] == original["config"]["budget"]


@pytest.mark.parametrize("failed", [False, True])
def test_batch_uses_one_owned_service_and_only_four_frozen_test_runs(tmp_path, monkeypatch, failed):
    batch, manifest, identity, _ = _source(tmp_path, monkeypatch)
    plan = selector_heldout.load_selector_heldout_plan("config.yaml", batch)
    monkeypatch.setattr(selector_heldout, "load_selector_heldout_plan", lambda *args: plan)
    monkeypatch.setattr(selector_heldout, "environment_snapshot", lambda **kwargs: {"fixture": True})
    monkeypatch.setattr(selector_heldout, "source_snapshot", lambda: {"fixture": True})
    service = []

    @contextmanager
    def server(settings, log_dir):
        service.append("started")
        try:
            yield ["fixture-server"]
        finally:
            service.append("stopped")

    calls = []

    def baseline(config, *, split, saved_skill):
        calls.append((deepcopy(config), split, saved_skill.read_bytes()))
        if failed:
            raise RuntimeError("bounded fixture failure")
        run = Path(config["experiment"]["output_root"]) / "run"
        summary = {"status": "completed", "dataset": "searchqa", "split": "test", "n": 50}
        _json(run / "run_summary.json", summary)
        _json(run / "model_identity.json", identity)
        _json(run / "data_manifest.json", manifest)
        predictions = [
            {
                "id": sample,
                "split": "test",
                "condition": config["experiment"]["condition"],
                "skill_id": file_sha256(saved_skill),
            }
            for sample in manifest["splits"]["test"]["ids"]
        ]
        (run / "predictions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in predictions), encoding="utf-8"
        )
        skill = run / "skills/evaluated.md"
        skill.parent.mkdir()
        skill.write_bytes(saved_skill.read_bytes())
        return run

    monkeypatch.setattr(selector_heldout, "managed_transformers_server", server)
    monkeypatch.setattr(selector_heldout, "run_baseline", baseline)

    report = selector_heldout.run_selector_heldout("config.yaml", batch)
    summary = json.loads((report / "summary.json").read_text())

    assert service == ["started", "stopped"]
    assert len(calls) == (1 if failed else 4)
    assert all(split == "test" and cfg["experiment"]["allow_test"] for cfg, split, _ in calls)
    assert summary["status"] == ("incomplete" if failed else "completed")
    assert summary["temporary_server_stopped"] is True
    assert summary["total_questions"] == 200
    assert summary["optimization_allowed"] is False
