"""Join frozen test outputs to A's held-out predictions by question and experiment seed."""

import argparse
import csv
import json
import statistics
import zipfile
from pathlib import Path


def records(lines, expected):
    rows = {}
    for line in lines:
        row = json.loads(line)
        if row["split"] != "test" or row["id"] in rows:
            raise ValueError("Invalid held-out prediction identity")
        rows[row["id"]] = row
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} distinct held-out IDs")
    return rows


def summarize(matrix, baseline_zip):
    completed = json.loads((matrix / "test-runs.json").read_text())
    frozen = json.loads((matrix / "frozen.json").read_text())
    failed_path = matrix / "development-failures.json"
    failures = json.loads(failed_path.read_text()) if failed_path.exists() else {}
    valid = {job["key"] for job in frozen}
    expected_keys = {
        f"{d}-{s}-{p}"
        for d in ("searchqa", "hotpotqa")
        for s in (0, 42, 127)
        for p in ("improved", "ablation")
    }
    if valid | set(failures) != expected_keys or valid & set(failures) or set(completed) != valid:
        raise ValueError("Complete the frozen matrix before summarizing")
    metrics, cases = [], []
    with zipfile.ZipFile(baseline_zip) as archive:
        for job in frozen:
            key = job["key"]
            dataset, seed, policy = key.split("-")
            expected = 50 if dataset == "searchqa" else 1000
            suffix = f"/runs/seed-{seed}/original/"
            candidates = [
                n
                for n in archive.namelist()
                if f"/heldout-{dataset}/" in n and suffix in n and n.endswith("/predictions.jsonl")
            ]
            (member,) = candidates
            with archive.open(member) as f:
                original = records(f, expected)
            test = Path(completed[key])
            with (test / "predictions.jsonl").open() as f:
                changed = records(f, expected)
            if original.keys() != changed.keys():
                raise ValueError(f"Held-out ID mismatch in {key}")
            observed = list(changed.values())
            if any(row["skill_id"] != job["sha256"] or row["condition"] != policy for row in observed):
                raise ValueError(f"Skill or condition differs from freeze in {key}")
            counts = dict(gained=0, lost=0, both_correct=0, both_wrong=0)
            for identity, row in changed.items():
                before = original[identity]
                pair = (bool(before["em"]), bool(row["em"]))
                outcome = {
                    (False, True): "gained",
                    (True, False): "lost",
                    (True, True): "both_correct",
                    (False, False): "both_wrong",
                }[pair]
                counts[outcome] += 1
                cases.append(
                    dict(
                        dataset=dataset,
                        seed=seed,
                        policy=policy,
                        id=identity,
                        outcome=outcome,
                        question=row["question"],
                        gold=json.dumps(row["gold_answers"], ensure_ascii=False),
                        original=before["predicted_answer"],
                        prediction=row["predicted_answer"],
                        original_f1=before["f1"],
                        f1=row["f1"],
                    )
                )
            test_info = json.loads((test / "run_summary.json").read_text())
            row = dict(dataset=dataset, seed=seed, policy=policy, n=expected, **counts)
            for field in ("em", "f1", "latency_s"):
                row[field] = statistics.mean(r[field] for r in observed)
                row[f"original_{field}"] = statistics.mean(r[field] for r in original.values())
            (batch_summary,) = [
                p
                for p in (matrix / key).glob("*/summary.json")
                if json.loads(p.read_text())["status"] == "completed"
            ]
            batch = json.loads(batch_summary.read_text())
            control = Path(json.loads((batch_summary.parent / "control.json").read_text())["path"])
            (control_validation,) = (control.parent.parent / "selected_val").glob("*/run_summary.json")
            summary_name = member.removesuffix("predictions.jsonl") + "run_summary.json"
            control_test = json.loads(archive.read(summary_name))
            comparisons = [
                ("original_evolution", json.loads((control / "run_summary.json").read_text())),
                ("original_validation", json.loads(control_validation.read_text())),
                ("original_test", control_test),
                ("test", test_info),
            ]
            for phase, info in comparisons + [
                (phase, json.loads((Path(batch[phase]) / "run_summary.json").read_text()))
                for phase in ("evolution", "validation")
            ]:
                if phase in {"validation", "original_validation"}:
                    for name in ("em", "f1"):
                        row[f"{phase}_{name}"] = info[name]
                for name in (
                    "calls",
                    "prompt_tokens",
                    "completion_tokens",
                    "failed_calls",
                    "pending_calls",
                    "unknown_usage_calls",
                    "sum_call_latency_s",
                ):
                    row[f"{phase}_{name}"] = info["usage"][name]
            metrics.append(row)
    for filename, table in (("results-by-seed.csv", metrics), ("paired-predictions.csv", cases)):
        if not table:
            continue
        path = matrix / filename
        with path.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
        path.with_suffix(".tmp").replace(path)

    write_report(matrix, metrics, failures)


def write_report(matrix, metrics, failures):
    lines = [
        "# 成员 B 的冻结测试结果",
        "",
        "以下 EM 和 F1 均为百分数。每个数据集的三个种子使用同一组测试题。"
        "原方法运行于 RTX 5090，改进与消融运行于 A800 MIG 3g.40gb。采样及延迟均可能受硬件影响。",
        "",
        "| 数据集 | 种子 | 策略 | 验证 EM | 测试 EM | 原方法 EM | 测试 F1 | 原方法 F1 | 改对 | 改错 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in metrics:
        lines.append(
            f"| {r['dataset']} | {r['seed']} | {r['policy']} | {100 * r['validation_em']:.2f} | "
            f"{100 * r['em']:.2f} | {100 * r['original_em']:.2f} | {100 * r['f1']:.2f} | "
            f"{100 * r['original_f1']:.2f} | {r['gained']} | {r['lost']} |"
        )
    if failures:
        lines += [
            "",
            "## 按预设尝试上限结束的开发运行",
            "",
            f"计划 12 组，{len(metrics)} 组产生可测试的技能，{len(failures)} 组未产生。"
            "下列组的测试 EM/F1 缺失，各组实际消耗单列。",
            "",
        ]
        for key, failure in sorted(failures.items()):
            usage = failure["usage"]
            lines.append(
                f"- {key}，{failure['reason']}。共 {usage['calls']} 次调用，"
                f"输入 {usage['prompt_tokens']}、输出 {usage['completion_tokens']} token。"
            )
    lines += [
        "",
        "## 消融与成本",
        "",
        "下表仅对比较双方均有成绩的种子计算配对均值，失败可能影响该均值的代表性。EM 和 F1 以百分点表示。"
        "调用和生成 token 为进化、独立验证、冻结测试三阶段之和，再对种子取均值。",
        "",
        "| 数据集 | 比较 | 可配对种子数 | Δ EM | Δ F1 | Δ 调用 | Δ 生成 token |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in ("searchqa", "hotpotqa"):
        rows = {(r["seed"], r["policy"]): r for r in metrics if r["dataset"] == dataset}
        for left, right in (("improved", "original"), ("ablation", "original"), ("improved", "ablation")):
            diffs = []
            for seed in ("0", "42", "127"):
                if (seed, left) not in rows or (right != "original" and (seed, right) not in rows):
                    continue
                a = rows[seed, left]
                b = a if right == "original" else rows[seed, right]
                prefix = "original_" if right == "original" else ""
                delta = [100 * (a[name] - b[prefix + name]) for name in ("em", "f1")]
                for cost in ("calls", "completion_tokens"):
                    delta.append(
                        sum(
                            a[f"{p}_{cost}"] - b[f"{prefix}{p}_{cost}"]
                            for p in ("evolution", "validation", "test")
                        )
                    )
                diffs.append(delta)
            values = " | ".join(f"{statistics.mean(column):+.2f}" for column in zip(*diffs, strict=True))
            if not diffs:
                values = "— | — | — | —"
            lines.append(f"| {dataset} | {left} − {right} | {len(diffs)} | {values} |")
    lines += [
        "",
        "## 训练反馈与候选修改",
        "",
        "下面按最小、零、最大验证 EM 差值各展示至多一个实际变异。只纳入实际选题集合与原规则"
        "回放不同的父代。同一父代、同一批预测上的回放用于确认选题差异。子代相对父代的分差"
        "描述这一次修改，种子间采样和整条进化路径也会影响最终结果。",
        "",
    ]
    for dataset in ("searchqa", "hotpotqa"):
        for policy in ("improved", "ablation"):
            candidates = []
            changed = touched = total = 0
            for seed in (0, 42, 127):
                key = f"{dataset}-{seed}-{policy}"
                if key in failures:
                    continue
                (summary,) = [
                    p
                    for p in (matrix / key).glob("*/summary.json")
                    if json.loads(p.read_text())["status"] == "completed"
                ]
                trace = json.loads((summary.parent / "feedback-trace.json").read_text())
                for batch in trace["batches"]:
                    total += 1
                    if not batch["actual_vs_original_membership"]:
                        continue
                    changed += 1
                    touched += bool(batch["observed_mutations"])
                    for child in batch["observed_mutations"]:
                        delta = child["val_em"] - child["parent_val_em"]
                        candidates.append(
                            (delta, seed, batch["evaluation_id"], child["child"], child["retained"])
                        )
            lines.append(
                f"- {dataset} / {policy} 共 {total} 批，其中 {changed} 批换题，"
                f"{touched} 批的父代随后用于产生成功解析的变异候选。"
            )
            for label, population, choose in (
                ("下降", [c for c in candidates if c[0] < 0], min),
                ("持平", [c for c in candidates if c[0] == 0], min),
                ("上升", [c for c in candidates if c[0] > 0], max),
            ):
                if population:
                    delta, seed, parent, child, kept = choose(population)
                    decision = "保留" if kept else "淘汰"
                    lines.append(
                        f"  - {label}样例，seed {seed}，父代评估 `{parent}`，子代 `{child}`，"
                        f"验证 EM 变化 {100 * delta:+.2f} 个百分点，{decision}。"
                    )
                else:
                    lines.append(f"  - 本组未观察到{label}样例。")
    lines.extend(
        [
            "",
            "单题核对见 paired-predictions.csv，逐种子计量见 results-by-seed.csv。"
            "各条件 feedback-trace.json、history.jsonl 和 operators 目录保存实际训练题、提示、"
            "新技能正文及保留决定。",
        ]
    )
    target = matrix / "member-b-results.md"
    target.with_suffix(".tmp").write_text("\n".join(lines) + "\n", encoding="utf-8")
    target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("baseline_zip", type=Path)
    args = parser.parse_args()
    summarize(args.matrix, args.baseline_zip)
