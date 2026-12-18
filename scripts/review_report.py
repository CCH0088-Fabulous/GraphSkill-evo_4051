# 从随仓库发布的固定逐题分数和账本复算报告表 4 与表 5。脚本运行时只读已有证据，适合面试现场演示。
"""Recompute the report's paired A30 results and token costs from published scores."""
import csv
import hashlib
import io
import json
from pathlib import Path

from repro.evaluation.same_environment import paired_summary

# 从脚本位置定位仓库，结果路径不随启动命令时的工作目录变化。
SUMMARY = Path(__file__).resolve().parents[1] / "outputs/exploration/summary"
BATCH = SUMMARY / "same-environment/20261208T031509044766Z"


# The report is tied to one published batch and its development ledger.
DIGESTS = {
    "protocol-freeze.json": "faac9476b8980095b65eb68633f9a77f1436fd4a288cbcebe30a207acecc07f2",
    "paired-by-question.csv": "2594c93742a0e54ffbb142986da881da87005a85575b0161ee152e8ec53a4ad3",
    "run-accounting.csv": "b59175bf34032c2ad71fcd031c3f6979187e5903e744c3bac1fa0d00f346a362",
    "development-cost-by-run.csv": "e364c0c4980c3d42c7d0cc94e2b5c07e4a36073142121d9661dc2026795092f2",
}


def verified_text(path):
    # 接收发布输入路径，核对支持的文件名与内容指纹，返回 UTF-8 文本。
    # 先核验发布时的原始字节摘要，再解码；文本解析不能替代文件身份校验。
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != DIGESTS[path.name]:
        raise ValueError(f"Published input SHA-256 mismatch: {path.name}")
    return content.decode("utf-8")


def read_csv(path):
    # 接收发布 CSV 路径，在校验原始字节后返回由列名索引的逐行字典。
    # StringIO 将已校验的文本作为文件读取；DictReader 产出“列名 -> 字符串”的字典。
    return list(csv.DictReader(io.StringIO(verified_text(path), newline="")))


def count(row, field):
    # 接收账本行和字段名，把字段转成非负整数并返回，非法计数会报错。
    value = int(row[field])
    if value < 0:
        raise ValueError(f"Negative {field} for seed {row['seed']}")
    return value


def main():
    # 从固定发布目录读取冻结计划、逐题分数和两类账本，在终端打印指标区间和调用成本。
    # 读取实验前冻结的题目 ID 和 bootstrap 设置；这里只复算旧分数，不调用模型。
    protocol = json.loads(verified_text(BATCH / "protocol-freeze.json"))
    # runs[(seed, condition)][question_id] = {"em": 浮点数, "f1": 浮点数}。
    # 代码名 improved 对应报告名 combined，prefix 用于读取 CSV 中的列。
    runs = {}
    for row in read_csv(BATCH / "paired-by-question.csv"):
        for condition, prefix in (("original", "original"), ("improved", "combined")):
            by_id = runs.setdefault((int(row["seed"]), condition), {})
            identifier = row["question_id"]
            if identifier in by_id:
                raise ValueError(f"Duplicate seed/question pair: {row['seed']}/{identifier}")
            by_id[identifier] = {metric: float(row[f"{prefix}_{metric}"]) for metric in ("em", "f1")}

    # 按题对齐并计算四格、均值和区间；中间的逐题明细已发布，此处用 _ 接收而不展示。
    scores, _, interval = paired_summary(
        runs, protocol["test_ids"],
        resamples=protocol["bootstrap_resamples"], random_seed=protocol["bootstrap_seed"],
    )
    development = [r for r in read_csv(SUMMARY / "research-summary/development-cost-by-run.csv")
                   if r["panel"] == "selector-test" and r["dataset"] == "searchqa"]
    frozen = read_csv(BATCH / "run-accounting.csv")
    ledger = []
    for policy in ("original", "improved"):
        dev = [r for r in development if r["selector"] == policy]
        test = [r for r in frozen if r["condition"] == policy]
        expected_seeds = set(protocol["seeds"])
        # 每个种子各有“含初始化的进化”和“最终验证”两条开发账本；冻结测试另计。
        expected_stages = {(s, phase) for s in expected_seeds
                           for phase in ("validation", "evolution_including_initialization")}
        # 同时核对行数和身份集合，防止重复行抵消缺失行，产生表面完整的成本合计。
        if len(dev) != len(expected_stages) or {(int(r["seed"]), r["phase"]) for r in dev} != expected_stages:
            raise ValueError(f"Incomplete or duplicate development ledger rows for {policy}")
        if len(test) != len(expected_seeds) or {int(r["seed"]) for r in test} != expected_seeds:
            raise ValueError(f"Incomplete or duplicate frozen ledger rows for {policy}")
        # 按输出表头顺序汇总五列；这里的复用请求数不表示本次又产生了模型调用。
        totals = [sum(count(r, field) for r in group) for group, field in (
            (dev, "calls"), (dev, "completion_tokens"), (test, "calls"),
            (test, "prompt_tokens"), (test, "completion_tokens"),
        )]
        label = "combined" if policy == "improved" else policy
        ledger.append((label, totals))

    # 逐题分数和成本全部校验通过后才展示，防止前半张表被误认为已完成复算。
    print("Table 4   Original vs. combined on the fixed SearchQA test questions")
    print("Seed     Original EM/F1    Combined EM/F1    Gains / losses")
    for row in scores:
        print(f"{str(row['seed']):<8} {row['original_em_percent']:5.2f} / {row['original_f1_percent']:5.2f}"
              f"      {row['combined_em_percent']:5.2f} / {row['combined_f1_percent']:5.2f}"
              f"        {row['only_combined_correct']:g} / {row['only_original_correct']:g}")
    print(f"Mean EM difference: {interval['delta_em_pp']:+g} pp"
          f" (95% interval {interval['ci95_low_pp']:+g} to {interval['ci95_high_pp']:+g})")

    print("\nTable 5   Model calls and tokens (development includes final validation)")
    print("Policy      Dev calls   Dev output   Test calls   Test input   Test output")
    for label, totals in ledger:
        print(f"{label:<10}" + "".join(f"{total:12,d}" for total in totals))
    print("The 100 combined test calls were reused from the earlier A30 batch.")


if __name__ == "__main__":
    main()
