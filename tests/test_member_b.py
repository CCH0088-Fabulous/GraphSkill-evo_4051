"""Historical replay and paired development boundaries on persisted run records."""

import json

import pytest

from repro.config import load_config
from repro.experiments.evolution import run_evolution_experiment
from scripts.replay_failure_selection import replay
from scripts.run_member_b import run


def test_replay_old_events_once_per_evaluation_and_detect_corruption(tmp_path):
    config = load_config(
        "configs/offline.searchqa.yaml",
        [
            f"experiment.output_root={tmp_path}",
            "evolution.generations=2",
            "evolution.train_eval_num=5",
            "evolution.reflection_failure_k=3",
        ],
    )
    control = run_evolution_experiment(config, offline=True)
    path = control / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    selections = [e for e in events if e["event"] == "training_failure_batch"]
    for event in selections:
        del event["evaluation_id"]
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    result = replay(control)
    assert result["synthetic"] and result["oversubscribed"] == result["train_evaluations"]
    assert 2 * result["train_evaluations"] == len(selections)
    mutations = [m for b in result["batches"] for m in b["observed_original_mutations"]]
    assert {m["operator"] for m in mutations} == {"mutation_graph", "mutation_other"}
    with pytest.raises(ValueError, match="real original"):
        run(control, "improved", tmp_path / "real")
    selections[-1]["selected_ids"] = []
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="does not replay"):
        replay(control)


@pytest.mark.parametrize("policy", ["improved", "ablation"])
def test_replay_records_applied_policy_and_child_outcome(tmp_path, policy):
    config = load_config(
        "configs/offline.searchqa.yaml",
        [
            f"experiment.output_root={tmp_path}",
            f"experiment.condition={policy}",
            f"evolution.selector={policy}",
            "evolution.generations=2",
            "evolution.train_eval_num=5",
            "evolution.reflection_failure_k=3",
        ],
    )
    result = replay(run_evolution_experiment(config, offline=True))
    assert result["policy"] == policy
    for batch in result["batches"]:
        assert batch["actual_selected_ids"] == batch["selected_ids"][policy]
    mutations = [m for b in result["batches"] for m in b["observed_mutations"]]
    assert mutations
    assert all(isinstance(m["retained"], bool) and 0 <= m["parent_val_em"] <= 1 for m in mutations)


def test_finalization_accounts_for_exhausted_operators_and_blocks_missing_slots(tmp_path, monkeypatch):
    from pathlib import Path

    from repro.artifacts.fingerprints import file_sha256

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_member_b_matrix import matrix

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    controls, output = tmp_path / "controls", tmp_path / "matrix"
    for dataset in ("searchqa", "hotpotqa"):
        for seed in (0, 42, 127):
            control = (
                controls
                / "profile"
                / "batch"
                / "runs"
                / f"seed-{seed}"
                / dataset
                / "original/run/config.json"
            )
            save(control, {"origin": "fixture"})
            for policy in ("improved", "ablation"):
                root = output / f"{dataset}-{seed}-{policy}" / "batch"
                run_path = root / policy / "run"
                save(root / "control.json", {"config_sha256": file_sha256(control)})
                save(
                    run_path / "config.json",
                    {
                        "experiment": {"condition": policy, "allow_test": False, "seed": seed},
                        "evolution": {"selector": policy},
                        "data": {"dataset": dataset},
                    },
                )
                summary = run_path / "run_summary.json"
                exhausted = {
                    "status": "failed",
                    "synthetic": False,
                    "backend_offline": False,
                    "error": "Operator phase 'initialization' exhausted 6 attempts",
                    "usage": {"calls": 6},
                }
                save(summary, exhausted)
    save(summary, {**exhausted, "error": "Service interrupted"})
    with pytest.raises(ValueError, match="No terminal development outcome"):
        matrix(controls, output, finalize_attempts=True)
    assert not (output / "frozen.json").exists()
    save(summary, exhausted)
    matrix(controls, output, finalize_attempts=True)
    assert len(json.loads((output / "development-failures.json").read_text())) == 12
    assert json.loads((output / "frozen.json").read_text()) == []
    assert json.loads((output / "test-runs.json").read_text()) == {}
