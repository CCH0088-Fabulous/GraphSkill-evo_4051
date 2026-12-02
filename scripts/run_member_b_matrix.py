"""Pair both policies with six real controls, freeze all twelve skills, then evaluate."""

import argparse
import json
import re
from pathlib import Path

from replay_failure_selection import replay
from run_member_b import run

from repro.artifacts.fingerprints import file_sha256
from repro.experiments.baselines import run_baseline
from repro.serving.lifecycle import managed_transformers_server


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def bounded_failure(root, policy, seed, dataset, control):
    """Only an exhausted development operator can close a slot without a selected skill."""
    matches = []
    for path in root.glob(f"*/{policy}/*/run_summary.json"):
        info = read(path)
        config = read(path.parent / "config.json")
        provenance = read(path.parents[2] / "control.json")
        if (
            info["status"] == "failed"
            and not info["synthetic"]
            and not info["backend_offline"]
            and config["experiment"]["condition"] == policy
            and config["evolution"]["selector"] == policy
            and config["experiment"]["seed"] == seed
            and not config["experiment"]["allow_test"]
            and config["data"]["dataset"] == dataset
            and provenance["config_sha256"] == file_sha256(control)
            and re.fullmatch(
                r"Operator phase '(?:initialization|generation_\d+)' exhausted \d+ attempts",
                info.get("error") or "",
            )
        ):
            matches.append(dict(summary=str(path), reason=info["error"], usage=info["usage"]))
    if len(matches) > 1:
        raise ValueError(f"Multiple exhausted runs for {root}")
    return matches[0] if matches else None


def matrix(controls: Path, output: Path, *, finalize_attempts=False):
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "frozen.json"
    if not frozen.exists():
        jobs = []
        failed = {}
        for dataset in ("searchqa", "hotpotqa"):
            for seed in (0, 42, 127):
                pattern = f"*/*/runs/seed-{seed}/{dataset}/original/*/config.json"
                (control_file,) = controls.glob(pattern)
                for policy in ("improved", "ablation"):
                    key = f"{dataset}-{seed}-{policy}"
                    root = output / key
                    completed = [p for p in root.glob("*/summary.json") if read(p)["status"] == "completed"]
                    if completed:
                        (record,) = completed
                        batch = record.parent
                    elif finalize_attempts:
                        failure = bounded_failure(root, policy, seed, dataset, control_file)
                        if not failure:
                            raise ValueError(f"No terminal development outcome for {key}")
                        failed[key] = failure
                        continue
                    else:
                        batch = run(control_file.parent, policy, root)
                    result = read(batch / "summary.json")
                    evolution = Path(result["evolution"])
                    save(batch / "feedback-trace.json", replay(evolution))
                    selection = read(batch / "selection.json")
                    skill = Path(selection["path"])
                    if file_sha256(skill) != selection["sha256"]:
                        raise ValueError(f"Selected skill changed: {key}")
                    cfg = read(evolution / "config.json")
                    if (
                        cfg["experiment"]["seed"],
                        cfg["experiment"]["condition"],
                        cfg["data"]["dataset"],
                    ) != (
                        seed,
                        policy,
                        dataset,
                    ):
                        raise ValueError(f"Incorrect development job: {key}")
                    cfg["experiment"].update(allow_test=True, output_root=str(output / "test" / key))
                    jobs.append(dict(key=key, skill=str(skill), sha256=selection["sha256"], config=cfg))
        save(output / "development-failures.json", failed)
        save(frozen, jobs)
    jobs = read(frozen)
    failure_path = output / "development-failures.json"
    failures = set(read(failure_path)) if failure_path.exists() else set()
    expected = {
        f"{d}-{s}-{p}"
        for d in ("searchqa", "hotpotqa")
        for s in (0, 42, 127)
        for p in ("improved", "ablation")
    }
    keys = {j["key"] for j in jobs}
    if len(keys) != len(jobs) or keys & failures or keys | failures != expected:
        raise ValueError("All twelve development outcomes must be accounted for before test")
    pending = []
    results = {}
    for job in jobs:
        if file_sha256(Path(job["skill"])) != job["sha256"]:
            raise ValueError(f"Frozen skill changed: {job['key']}")
        root = Path(job["config"]["experiment"]["output_root"])
        previous = [p for p in root.glob("*/run_summary.json") if read(p)["status"] == "completed"]
        if previous:
            (p,) = previous
            results[job["key"]] = str(p.parent)
        else:
            pending.append(job)
    if pending:
        from repro.artifacts import RunStore

        server = RunStore(output / "heldout-services")
        with managed_transformers_server(pending[0]["config"]["model"], server.path / "logs"):
            for job in pending:
                path = run_baseline(job["config"], split="test", saved_skill=Path(job["skill"]))
                if read(path / "run_summary.json")["status"] != "completed":
                    raise RuntimeError(f"Incomplete test: {path}")
                results[job["key"]] = str(path)
    save(output / "test-runs.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controls", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--finalize-attempts",
        action="store_true",
        help="Freeze completed skills and record bounded failures after all slots are attempted",
    )
    args = parser.parse_args()
    matrix(args.controls.resolve(), args.output.resolve(), finalize_attempts=args.finalize_attempts)
