# 验证已经保存的选择事件能按该次运行实际使用的策略恢复，并能发现被改动的反馈证据。
"""The recovered replay distinguishes lexical-only from coverage-only ablation."""

import json

import pytest

from repro.config import load_config
from repro.experiments.evolution import run_evolution_experiment
from scripts.replay_failure_selection import replay


@pytest.mark.parametrize("selector", ["original", "ablation", "lexical_only", "improved"])
def test_recovered_replay_checks_the_actual_selector(tmp_path, selector):
    # 接收临时目录和待测策略，运行合成进化并回放，再修改记录来确认回放能拒绝不一致证据。
    condition = "ablation" if selector == "lexical_only" else selector
    config = load_config(
        "configs/offline.searchqa.yaml",
        [
            f"experiment.output_root={tmp_path}",
            f"experiment.condition={condition}",
            f"evolution.selector={selector}",
            "evolution.generations=2",
            "evolution.train_eval_num=5",
            "evolution.reflection_failure_k=3",
        ],
    )
    run = run_evolution_experiment(config, offline=True)
    result = replay(run)
    assert result["synthetic"]
    assert result["selector"] == selector
    assert result["train_evaluations"] > 0
    assert all(
        b["actual_selected_ids"] == b["selected_ids"][selector]
        for b in result["batches"]
    )
    events_path = run / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    next(e for e in events if e["event"] == "training_failure_batch")["selected_ids"] = []
    events_path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="does not replay"):
        replay(run)
