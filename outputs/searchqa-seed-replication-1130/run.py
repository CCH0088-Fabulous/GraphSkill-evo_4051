"""SearchQA seed replication. Launch once from the project root."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from repro.artifacts.fingerprints import file_sha256
from repro.artifacts.model_identity import capture_model_identity
from repro.config import load_config, resolve_path
from repro.datasets.manifests import verify_manifest, verify_manifest_reference
from repro.experiments.baselines import run_baseline
from repro.experiments.evolution import run_evolution_experiment
from repro.integration.model_bridge import OperatorAttemptLimit
from repro.serving.lifecycle import managed_transformers_server

root = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def record(name, value):
    # Immutable receipts. Refuse a duplicate launch in this directory.
    with (root / name).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2)


def check_run(path):
    summary = read(path / "run_summary.json")
    if summary["status"] != "completed" or summary["synthetic"] or summary["backend_offline"]:
        raise RuntimeError(f"Incomplete real run: {path}")
    return summary


def score(config, skill, split, folder):
    cfg = deepcopy(config)
    cfg["experiment"].update(output_root=str(folder), allow_test=split == "test")
    path = run_baseline(cfg, split=split, saved_skill=skill)
    summary = check_run(path)
    rows = [json.loads(line) for line in (path / "predictions.jsonl").read_text().splitlines()]
    expected = 30 if split == "val" else 50
    ids = [r["id"] for r in rows]
    if (len(rows) != expected or len(set(ids)) != expected or
            any(r["split"] != split or r["skill_id"] != file_sha256(skill) for r in rows)):
        raise ValueError(f"Wrong sample or skill identity in {path}")
    return dict(path=str(path), n=expected, em=summary["em"], f1=summary["f1"])


def main():
    (template,) = Path("outputs/linux-transformers").glob("*/*/runs/seed-42/searchqa/original/*/config.json")
    base = load_config(template)
    manifest = verify_manifest(resolve_path(base["data"]["split_dir"]))
    verify_manifest_reference(manifest, template.parent / "data_manifest.json")
    model = read(template.parent / "model_identity.json")["fingerprint_sha256"]
    jobs = {}
    for seed in (1, 2):
        for policy in ("original", "ablation"):
            key = f"seed-{seed}-{policy}"
            cfg = deepcopy(base)
            cfg["experiment"].update(seed=seed, condition=policy, allow_test=False,
                                     output_root=str(root / key / "evolution"))
            cfg["evolution"]["selector"] = policy
            jobs[key] = cfg
    record("plan.json", dict(created=datetime.now(timezone.utc).isoformat(), model=model,
                             template_sha256=file_sha256(template), runner_sha256=file_sha256(Path(__file__)),
                             manifest_sha256=file_sha256(template.parent / "data_manifest.json"),
                             primary="paired test EM, coverage minus original; report both seeds and all failures",
                             secondary="F1 and independent validation",
                             scope="Same 50 previously evaluated SearchQA test IDs; seed replication only",
                             jobs=jobs))
    if capture_model_identity(base["model"], synthetic=False)["fingerprint_sha256"] != model:
        raise ValueError("Model bytes differ from the first experiment")
    print("Verified model fingerprint and data manifest; starting local inference", flush=True)
    frozen, failures, results = {}, {}, {}
    with managed_transformers_server(base["model"], root / "server"):
        for key, cfg in jobs.items():
            print(f"Development: {key}", flush=True)
            try:
                run = run_evolution_experiment(cfg)
            except OperatorAttemptLimit as exc:
                (summary,) = Path(cfg["experiment"]["output_root"]).glob("*/run_summary.json")
                failures[key] = dict(reason=str(exc), summary=str(summary), usage=read(summary)["usage"])
                record(key + "-failure.json", failures[key])
                continue
            check_run(run)
            skill = run / "upstream/best_skill.md"
            val = score(cfg, skill, "val", root / key / "validation")
            frozen[key] = dict(skill=str(skill), sha256=file_sha256(skill), validation=val, evolution=str(run))
            record(key + "-selection.json", frozen[key])
        record("freeze.json", dict(selected=frozen, failed=failures))
        for key, entry in frozen.items():
            skill = Path(entry["skill"])
            if file_sha256(skill) != entry["sha256"]:
                raise ValueError(f"Frozen skill changed: {key}")
            results[key] = score(jobs[key], skill, "test", root / key / "test")
            record(key + "-test.json", results[key])
    pairs = {}
    for seed in (1, 2):
        orig, coverage = [results.get(f"seed-{seed}-{p}") for p in ("original", "ablation")]
        if orig and coverage:
            def predictions(result):
                return {r["id"]: r for line in (Path(result["path"]) / "predictions.jsonl").read_text().splitlines()
                        if (r := json.loads(line))}
            a, b = predictions(orig), predictions(coverage)
            if a.keys() != b.keys():
                raise ValueError("Test IDs differ across the pair")
            pairs[seed] = dict(delta_em=coverage["em"]-orig["em"], delta_f1=coverage["f1"]-orig["f1"],
                               gained=sum(b[i]["em"] > a[i]["em"] for i in a),
                               lost=sum(b[i]["em"] < a[i]["em"] for i in a))
    record("results.json", dict(test=results, paired=pairs, failed=failures))
    print("Replication complete", flush=True)


if __name__ == "__main__":
    main()
