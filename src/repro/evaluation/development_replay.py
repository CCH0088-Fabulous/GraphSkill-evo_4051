# 用已完成的开发运行复算四种训练失败选择策略。核对实际选择记录，并把样例变化对应到真实的变异子代。
"""Replay the selectors and trace feedback to mutations on one completed development run."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from repro.selectors import get_selector
from repro.selectors.coverage import feedback_signal


def records(path):
    # 接收 JSONL 路径，跳过空行，按原顺序逐条产出解析后的字典。
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def replay(run: Path) -> dict:
    # 接收一次完成且禁用测试的进化运行目录，返回实际策略、逐批选择、关联的变异和汇总统计。
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    policy = config["experiment"]["condition"]
    if config["experiment"]["allow_test"] or policy not in {"original", "ablation", "improved"}:
        raise ValueError("Supply a test-disabled evolution run")
    summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed":
        raise ValueError("Replay needs a completed run")
    selector = config["evolution"]["selector"]
    k = config["evolution"]["reflection_failure_k"]
    groups = defaultdict(list)
    for row in records(run / "predictions.jsonl"):
        if row["split"] == "test":
            raise ValueError("Test predictions found in a development run")
        if row["split"] == "train":
            groups[row["evaluation_id"]].append(row)
    events = [e for e in records(run / "events.jsonl") if e["event"] == "training_failure_batch"]
    # The pinned evaluator calls the hook for summary and reflection, in rollout order.
    if not groups or len(events) != 2 * len(groups):
        raise ValueError("Incomplete training evaluations or unmatched selection events")
    # Historical directories may be absolute on a different host. The run-relative
    # evaluation ID also names the parent and generation. Crossovers consume no feedback.
    # 关联变异时使用运行相对路径来匹配训练评估，兼容旧运行保存在另一台机器上的路径。
    mutation_children = defaultdict(list)
    for generation in records(run / "history.jsonl"):
        scores = {row["id"]: row["val_hard"] for row in generation.get("offspring", [])}
        survivors = {row["id"] for row in generation.get("next_population", [])}
        for operator in generation.get("operator_records", []):
            if operator["operator"] in {"mutation_other", "mutation_graph"}:
                for parent in operator["selected_parents"]:
                    origin = Path(parent["train_eval_dir"].replace("\\", "/"))
                    child = operator["child_id"]
                    key = origin.parts[-6:]
                    mutation_children[key].append(
                        {
                            "operator": operator["operator"],
                            "child": child,
                            "val_em": scores[child],
                            "parent_val_em": parent["val_hard"],
                            "retained": child in survivors,
                        }
                    )
    batches = []
    for index, (evaluation, rows) in enumerate(groups.items()):
        source = [row["id"] for row in rows]
        pair = events[index * 2 : index * 2 + 2]
        seed = pair[0]["seed"]
        choices = {
            name: [r["id"] for r in get_selector(name).select(rows, k=k, seed=seed)]
            for name in ("original", "ablation", "lexical_only", "improved")
        }
        # 两条调用记录都要与实际策略及所选顺序相符，其他策略的选择结果用于同批比较。
        for event in pair:
            if (
                event["selector"] != selector
                or event["seed"] != seed
                or event["source_ids"] != source
                or event.get("evaluation_id", evaluation) != evaluation
                or event["selected_ids"] != choices[selector]
            ):
                raise ValueError(f"Recorded selection does not replay at {evaluation}")
        failures = {row["id"]: row for row in rows if row["em"] == 0}
        batches.append(
            {
                "evaluation_id": evaluation,
                "skill_id": rows[0]["skill_id"],
                "observed_mutations": mutation_children[Path(evaluation).parts[-6:]],
                "actual_vs_original_membership": set(choices[selector]) != set(choices["original"]),
                "actual_selected_ids": choices[selector],
                "seed": seed,
                "failure_count": len(failures),
                "signal_counts": Counter(map(feedback_signal, failures.values())),
                "selected_ids": choices,
                "cases": [
                    {
                        key: row[key]
                        for key in ("id", "question", "predicted_answer", "gold_answers", "f1", "status")
                    }
                    for row in failures.values()
                ],
                "changed_membership": set(choices["original"]) != set(choices["improved"]),
                "changed_order_only": set(choices["original"]) == set(choices["improved"])
                and choices["original"] != choices["improved"],
                "lexical_rule_changed_membership": set(choices["improved"]) != set(choices["ablation"]),
            }
        )
    if policy == "original":
        for batch in batches:
            batch["observed_original_mutations"] = batch["observed_mutations"]
    return {
        "policy": policy,
        "selector": selector,
        "run": str(run.resolve()),
        "dataset": config["data"]["dataset"],
        "seed": config["experiment"]["seed"],
        "synthetic": bool(summary["synthetic"]),
        "k": k,
        "train_evaluations": len(batches),
        "oversubscribed": sum(b["failure_count"] > k for b in batches),
        "changed_membership": sum(b["changed_membership"] for b in batches),
        "changed_order_only": sum(b["changed_order_only"] for b in batches),
        "lexical_rule_changed_membership": sum(b["lexical_rule_changed_membership"] for b in batches),
        "batches": batches,
    }
