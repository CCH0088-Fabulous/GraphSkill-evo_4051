"""Run one paired development condition using a completed original run as the control."""

import argparse
import json
from pathlib import Path

from repro.artifacts.fingerprints import file_sha256
from repro.artifacts.model_identity import capture_model_identity
from repro.artifacts.store import RunStore
from repro.config import load_config, resolve_path
from repro.datasets.manifests import verify_manifest, verify_manifest_reference
from repro.experiments.baselines import run_baseline
from repro.experiments.evolution import run_evolution_experiment
from repro.serving.lifecycle import managed_transformers_server


def run(control: Path, policy: str, output: Path, split_dir: Path | None = None) -> Path:
    def read(name):
        return json.loads((control / name).read_text(encoding="utf-8"))

    original = read("config.json")
    summary = read("run_summary.json")
    if (
        original["experiment"]["allow_test"]
        or original["experiment"]["condition"] != "original"
        or original["evolution"]["selector"] != "original"
        or summary["status"] != "completed"
        or summary["synthetic"]
        or summary["backend_offline"]
    ):
        raise ValueError("Expected A's completed real original development run")
    if policy not in {"improved", "ablation"}:
        raise ValueError("Choose improved or ablation")
    cfg = load_config(
        control / "config.json", [f"experiment.condition={policy}", f"evolution.selector={policy}"]
    )
    for key, value in original["model"].items():
        if key not in {"local_path", "base_url"} and cfg["model"][key] != value:
            raise ValueError(f"Model setting differs from control: {key}")
    if split_dir:
        cfg["data"]["split_dir"] = str(split_dir.resolve())
    manifest = verify_manifest(resolve_path(cfg["data"]["split_dir"]))
    verify_manifest_reference(manifest, control / "data_manifest.json")
    identity = capture_model_identity(cfg["model"], synthetic=False)
    if identity["fingerprint_sha256"] != read("model_identity.json")["fingerprint_sha256"]:
        raise ValueError("Model fingerprint differs from control")

    report = RunStore(output.resolve())
    print(f"Paired development run: {report.path}", flush=True)
    report.save_json(
        "control.json",
        {
            "path": str(control.resolve()),
            "config_sha256": file_sha256(control / "config.json"),
            "model": identity["fingerprint_sha256"],
            "selector": policy,
            "seed": cfg["experiment"]["seed"],
            "dataset": cfg["data"]["dataset"],
            "budget": cfg["budget"],
        },
    )
    cfg["experiment"]["output_root"] = str(report.path / policy)
    try:
        with managed_transformers_server(cfg["model"], report.path / "server"):
            evolution = run_evolution_experiment(cfg)
            if json.loads((evolution / "run_summary.json").read_text())["status"] != "completed":
                raise RuntimeError("Evolution has failed predictions; inspect its summary")
            best = evolution / "upstream/best_skill.md"
            report.save_json(
                "selection.json",
                {
                    "path": str(best),
                    "sha256": file_sha256(best),
                    "selection_split": "val",
                    "test_examples_used": False,
                },
            )
            cfg["experiment"]["output_root"] = str(report.path / "selected_val")
            validation = run_baseline(cfg, split="val", saved_skill=best)
        metrics = json.loads((validation / "run_summary.json").read_text())
        report.save_json(
            "summary.json",
            {
                "status": metrics["status"],
                "evolution": str(evolution),
                "validation": str(validation),
                "em": metrics["em"],
                "f1": metrics["f1"],
            },
        )
        if metrics["status"] != "completed":
            raise RuntimeError("Validation has failed predictions; inspect its summary")
    except Exception as exc:
        report.record_event("paired_run_failed", error=str(exc))
        raise
    return report.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("policy", choices=("improved", "ablation"))
    parser.add_argument("--output", type=Path, default=Path("outputs/member-b"))
    parser.add_argument("--split-dir", type=Path, help="Relocated copy of the control's fixed dataset")
    args = parser.parse_args()
    print(run(args.control, args.policy, args.output, args.split_dir))
