# 离线重建开发失败分析。把原始验证失败及逐题证据与按题批注连接，生成分类表、题级统计和复核样本。
# 输入来自最终技能的验证运行，原始参考答案与分数在输出中保留。
"""Generate an AI-assisted development failure analysis draft.

Pass a fresh report name with --output-dir. Reports go under outputs/reproduction/reports/development-failure-analysis/.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

sys.dont_write_bytecode = True
INPUT_FILES = ("generate.py", "annotation-decisions.json", "skill-diagnosis-input.json",
               "assistant-crosscheck.json", "append_skill_diagnosis.py")
SOURCE_REPORT = "outputs/reproduction/reports/development-failures/20261205T151133+0800-dee232"


def sha256(path: Path) -> str:
    # 接收路径，分块读取原始文件，返回十六进制 SHA-256 指纹。
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, data) -> None:
    # 接收路径和可序列化数据，以新文件写入可读 JSON，文件已存在时抛出异常。
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def response_excerpt(response: str, terms: list[str]) -> str:
    # 接收原始回复与关键字，返回匹配词附近的短段，找不到时取回复开头。
    for term in terms:
        position = response.lower().find(term.lower())
        if position >= 0:
            return response[max(0, position - 120):position + 380]
    return response[:500]


def context_excerpt(context: str, decision: dict) -> str:
    # 接收题目上下文和批注指定的段落与关键词，返回供人工核查的上下文片段。
    excerpts = []
    requested = {title.lower() for title in decision.get("context_sections", [])}
    for section in re.split(r"\n\n(?=\[)", context):
        title = section.split("\n", 1)[0].strip("[]").lower()
        if title in requested:
            excerpts.append(section[:1600])
    for term in decision.get("context_terms", []):
        position = context.lower().find(term.lower())
        if position >= 0:
            excerpts.append(context[max(0, position - 80):position + 650])
    return "\n\n".join(excerpts)


def main() -> None:
    # 读取新报告目录参数，验证目标与原件位置，在临时目录生成证据并打印发布路径和统计。
    script = Path(__file__).resolve()
    repo = next(parent for parent in script.parents if (parent / "pyproject.toml").is_file())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        help="A new report name or a direct child of the development-failure-analysis reports folder")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O; evidence checks require Python assertions")
    expected_parent = repo / "outputs/reproduction/reports/development-failure-analysis"
    if args.output_dir is None:
        if script.parent.parent != expected_parent:
            parser.error("Supply a fresh report name, e.g. --output-dir review-01")
        report = script.parent
    else:
        target = args.output_dir
        report = ((expected_parent / target) if len(target.parts) == 1 else target).resolve()
        if report.parent != expected_parent.resolve():
            parser.error(f"Output must be a direct child of {expected_parent}")
        if report.exists():
            raise FileExistsError(f"Choose a fresh report directory: {report}")
    source_report = repo / SOURCE_REPORT
    if not (source_report / "inventory.json").is_file():
        raise FileNotFoundError(f"Restore the original development-failure inventory: {source_report}")
    # The standalone command also works from a source checkout without an editable install.
    sys.path.insert(0, str(repo / "src"))
    from repro.artifacts.report_directory import staged_report

    prepared = INPUT_FILES if args.output_dir is None else ()
    with staged_report(report, prepared_files=prepared) as staging:
        for name in INPUT_FILES:
            if not (staging / name).exists():
                shutil.copyfile(script.parent / name, staging / name)
        result = generate(repo, source_report, staging)
    print(json.dumps({"report": str(report), **result}, ensure_ascii=True), flush=True)


def generate(repo: Path, source_report: Path, report: Path) -> dict:
    # 接收仓库根目录、原始开发失败清单目录与工作报告目录。
    # 核对逐题证据后写出批注表、分组和来源清单，返回报告状态与分类统计。
    receipt = repo / "outputs/reproduction/summary/development-failure-analysis/source-sha256.json"
    archived_sources = json.loads(receipt.read_bytes())["files"]
    output_names = (
        "searchqa-annotated-failures.csv", "hotpotqa-annotated-failures.csv",
        "question-groups.csv", "taxonomy.json", "review-sample.json",
        "source-sha256.json", "analysis.md", "inventory.json",
    )
    payload = json.loads((report / "annotation-decisions.json").read_text(encoding="utf-8"))
    assert len(payload["annotations"]) == 65
    source_inventory = json.loads((source_report / "inventory.json").read_text())
    source_paths = {source_report / "inventory.json"}
    all_rows = []
    for dataset in ("searchqa", "hotpotqa"):
        path = source_report / f"{dataset}-development-failures.csv"
        assert sha256(path) == source_inventory["output_files"][path.name]["sha256"]
        source_paths.add(path)
        with path.open(encoding="utf-8", newline="") as handle:
            for original in csv.DictReader(handle):
                assert original["dataset"] == dataset and original["split"] == "val"
                assert original["classification"] == original["diagnosis"] == ""
                assert float(original["em"]) == 0.0
                all_rows.append(original)
                for field in ("result_path", "response_path", "example_path"):
                    evidence = repo / original[field]
                    assert "selected_val" in evidence.parts and "heldout" not in evidence.as_posix()
                    source_paths.add(evidence)
    # 清点原始失败行后记录来源文件的指纹，供逐题核验及生成后的复查。
    assert len(all_rows) == 159
    before = {path.relative_to(repo).as_posix(): sha256(path) for path in sorted(source_paths)}
    annotated = []
    groups = defaultdict(list)
    # 同一题可跨随机种子重复出现。先应用按题的判断，再合并该种子的单独修订。
    for original in all_rows:
        decision = dict(payload["annotations"][original["id"]])
        decision.update(decision.pop("overrides", {}).get(original["seed"], {}))
        result = json.loads((repo / original["result_path"]).read_text())
        example_path = original["example_path"]
        content = (repo / example_path).read_bytes()
        context_digest = hashlib.sha256(content).hexdigest()
        if archived_sources.get(example_path) != context_digest or before[example_path] != context_digest:
            raise ValueError(f"Example differs from the archived source checksum: {example_path}")
        example = json.loads(content)
        assert result["id"] == example["id"] == original["id"]
        assert result["question"] == example["question"] == original["question"]
        assert result["gold_answers"] == example["answers"] == json.loads(original["gold_answers"])
        assert result["predicted_answer"] == original["predicted_answer"]
        assert result["response"] == original["response"]
        assert result["em"] == float(original["em"]) and result["f1"] == float(original["f1"])
        assert before[original["result_path"]] == original["result_sha256"]
        assert before[original["response_path"]] == original["response_sha256"]
        row = dict(original)
        row.update(
            classification=decision["classification"],
            classification_zh=payload["taxonomy"][decision["classification"]]["label"],
            diagnosis=decision["diagnosis"],
            confidence=decision["symptom_confidence"],
            cause_status=decision["cause_status"],
            cause_confidence=decision["cause_confidence"],
            cause_hypothesis=decision["cause_hypothesis"],
            uncertainty=decision.get("uncertainty", "underlying_cause_uncertain"),
            response_excerpt=response_excerpt(original["response"], decision.get("quote_terms", [])),
            context_evidence_quote=context_excerpt(example["context"], decision),
            context_sha256=context_digest,
            analysis_origin="model_assisted_draft",
            status="model_assisted_draft",
            C_owner="member C",
            human_review_status="pending_member_c_review",
            assistant_crosscheck_status="pending_sample_review",
        )
        annotated.append(row)
        groups[(row["dataset"], row["id"])].append(row)
    assert set(payload["annotations"]) == {row["id"] for row in all_rows}
    after = {path.relative_to(repo).as_posix(): sha256(path) for path in sorted(source_paths)}
    assert before == after
    # 分别计算预测记录和不同问题的分母，保留同一问题在多次运行中失败的事实。
    dataset_stats = {}
    category_stats = []
    for dataset in ("searchqa", "hotpotqa"):
        rows = [row for row in annotated if row["dataset"] == dataset]
        dataset_groups = {key: values for key, values in groups.items() if key[0] == dataset}
        dataset_stats[dataset] = {
            "failure_rows": len(rows),
            "unique_failure_questions": len(dataset_groups),
            "selected_val_prediction_denominator": source_inventory["datasets"][dataset]["denominator"],
            "unique_validation_question_denominator": source_inventory["datasets"][dataset]["unique_validation_ids"],
            "failure_rows_by_seed": dict(Counter(row["seed"] for row in rows)),
            "failing_seed_count_by_unique_question": dict(Counter(str(len(values)) for values in dataset_groups.values())),
            "cause_status_counts": dict(Counter(row["cause_status"] for row in rows)),
        }
        for category, definition in payload["taxonomy"].items():
            selected = [row for row in rows if row["classification"] == category]
            if selected:
                category_stats.append({
                    "dataset": dataset, "category": category, "label": definition["label"],
                    "rows": len(selected), "row_denominator": len(rows),
                    "unique_questions": len({row["id"] for row in selected}),
                    "unique_question_denominator": len(dataset_groups),
                })
        with (report / f"{dataset}-annotated-failures.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (report / "question-groups.csv").open("x", encoding="utf-8", newline="") as handle:
        fields = ("dataset", "id", "question", "failure_rows", "failing_seeds", "observed_categories", "human_review_status")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (dataset, sample_id), rows in sorted(groups.items()):
            writer.writerow({
                "dataset": dataset, "id": sample_id, "question": rows[0]["question"],
                "failure_rows": len(rows), "failing_seeds": ",".join(sorted(row["seed"] for row in rows)),
                "observed_categories": "|".join(sorted({row["classification"] for row in rows})),
                "human_review_status": "pending_member_c_review",
            })
    write_json(report / "taxonomy.json", {
        "analysis_origin": "model_assisted_draft", "C_owner": "member C",
        "review_status": "pending_member_c_review", "categories": payload["taxonomy"],
        "coding_rules": [
            "Primary labels describe observable phenomena. Cause status and hypotheses are separate.",
            "F1 overlap groups are not used as causes.",
            "One primary label per row. A question may have different labels across seeds.",
            "Confidence means evidence strength, not human agreement or a calibrated probability.",
            "Original gold answers and saved EM/F1 are retained, including reference-conflict candidates.",
        ],
    })
    sample_ids = {
        "52ac78645e144b4598958d67920617dc": {"0", "42", "127"},
        "8065f2e8639848f5b2f16a4f2877b7c2": {"0", "42", "127"},
        "98773558971e490d8de41088e41a3207": {"0", "42"},
        "a66639dbb5ed4dfb9e65fe359ed8dc03": {"0", "42"},
        "5a76dc5f55429972597f13ec": {"0", "42", "127"},
        "5a747a1655429929fddd8442": {"0", "42", "127"},
        "5a74558455429979e2882906": {"0", "42", "127"},
        "5ae664e855429908198fa5bc": {"0"},
    }
    sample = [
        {"dataset": row["dataset"], "id": row["id"], "seed": row["seed"],
         "classification": row["classification"], "diagnosis": row["diagnosis"]}
        for row in annotated if row["seed"] in sample_ids.get(row["id"], set())
    ]
    assert len(sample) == 20
    write_json(report / "review-sample.json", {
        "analysis_origin": "model_assisted_draft", "reviewer_role": "assistant_crosscheck",
        "status": "pending_sample_review", "human_review_status": "pending_member_c_review", "rows": sample,
    })
    write_json(report / "source-sha256.json", {"files": before})
    markdown = [
        "# 开发失败研究分析初稿", "",
        "本稿标记为 model_assisted_draft，基于逐题阅读形成规则决策初稿，并请求另一助手抽样核查。成员 C 仍为分类负责人，人工复核状态为 pending_member_c_review。置信度表示证据把握程度。",
        "", "## 范围与方法", "",
        "范围为 A 两个开发批次的最终选中技能 selected_val。完整保留 159 行 EM=0 记录，其中 SearchQA 33 行、HotpotQA 126 行。不同题分别为 14 道和 51 道，共 65 道。原 gold、原始响应与原 EM/F1 随来源记录保留。",
        "",
        "所有行核对题目、参考、预测、原始 result、response 引用和来源哈希。阅读覆盖所有不同题的题面、gold 与各 seed 最终答案；响应及相关上下文用于定向核验。逐行区分可见症状、诊断初稿、推测原因和不确定状态。模型响应中的自述只作为回答行为证据。",
        "",
        "分类不使用 F1 高低作为根因。姓名范围、数字写法、单复数或复合词表述可以使 EM 为零，仅此不足以确认语义判断错误。参考冲突候选继续使用原评分。",
        "", "## 两种分母", "",
        "| 数据集 | 失败记录 / selected_val 预测 | 不同失败题 / 固定验证题 |",
        "|---|---:|---:|",
    ]
    for dataset, stats in dataset_stats.items():
        markdown.append(f"| {dataset} | {stats['failure_rows']} / {stats['selected_val_prediction_denominator']} | {stats['unique_failure_questions']} / {stats['unique_validation_question_denominator']} |")
    markdown += [
        "",
        "跨种子复用同题，159 行不能视作 159 道独立题。下表记录列以该数据集失败行数为分母，题目列以不同失败题数为分母。同题跨 seed 可进入不同类别，故题目列跨类别之和可超过不同失败题总数。",
        "", "## 可观察症状统计", "",
        "| 数据集 | 症状 | 记录 / 失败记录 | 不同题 / 不同失败题 |",
        "|---|---|---:|---:|",
    ]
    for stats in category_stats:
        markdown.append(f"| {stats['dataset']} | {stats['label']} | {stats['rows']} / {stats['row_denominator']} | {stats['unique_questions']} / {stats['unique_question_denominator']} |")
    markdown += [
        "", "## 代表性开发证据", "",
        "- faction & action 与 be/bee 两类词对的最终答案只保留一侧。be/bee 被固定去标点规则连成 bebee，F1=0 也包含格式和复合答案范围因素，证据见逐题 CSV 引用。",
        "- Gibran / Kahlil Gibran、Nicholas Edward Gonzalez / Nicholas Gonzalez 为姓名范围差异；Lake George 与 Lake George, New York 为限定词差异。TCL / Grauman、本名 / 笔名列作等价候选，待 C 核验。",
        "- 开发题 5a76dc5f55429972597f13ec 的上下文给 Carl Sandburg 生于 1878、Lawrence Durrell 生于 1912，三 seed 均据此答 Carl Sandburg，原 gold 却为 Lawrence George Durrell。这是 1 道题、3 行参考冲突候选，原分数保留并请求 C 核实。",
        "- Moloko Plus 的上下文同时有 highball cocktail 和 milk instead of alcohol 描述，其是非偏差留待语境/参考复核。Ghaur 题的角色到种族桥接句缺失，响应自行补足阵营关联，具体归因仍不确定。",
        "- seed 0 的 5ae664e855429908198fa5bc 有原截断标记和空计分答案。其他放弃回答需分别核查题意、证据充分性和桥接过程。",
        "", "## 复核与交接", "",
        "C_owner 为 member C，human_review_status 为 pending_member_c_review。review-sample.json 列出 20 行请求另一助手抽查，助手抽查不替代 C 的人工签字。",
        "",
        "从仓库根目录执行 `python outputs/reproduction/summary/development-failure-analysis/generate.py --output-dir review-01`。先交接原始 development-failures 清单及其引用的逐题文件。新报告写入 `outputs/reproduction/reports/development-failure-analysis/review-01/`，再次复算请换一个目录名。",
    ]
    (report / "analysis.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    final_names = ["annotation-decisions.json", "generate.py", *output_names[:-1]]
    inventory = {
        "schema_version": 1, "status": "model_assisted_draft", "human_review_status": "pending_member_c_review",
        "C_owner": "member C", "assistant_crosscheck_status": "pending_sample_review",
        "source_report": SOURCE_REPORT, "datasets": dataset_stats,
        "total_rows": len(annotated), "total_unique_questions": len(groups), "category_statistics": category_stats,
        "confidence_definition": "evidence strength, not human agreement or calibrated probability",
        "source_preservation": {"files": len(before), "before_after_sha256_equal": True, "manifest": "source-sha256.json"},
        "original_gold_and_scores_retained": True, "inference_requests": 0,
        "review_sample_rows": len(sample),
        "output_files": {name: {"bytes": (report / name).stat().st_size, "sha256": sha256(report / name)} for name in final_names},
    }
    write_json(report / "inventory.json", inventory)
    import runpy
    runpy.run_path(str(report / "append_skill_diagnosis.py"), run_name="__main__")
    return {"status": inventory["status"], "datasets": dataset_stats, "categories": category_stats,
            "preserved_files": len(before), "sample_rows": len(sample)}


if __name__ == "__main__":
    main()
