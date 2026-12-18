# 在已有开发失败分析中补充最终技能的原文证据和定向复核结果。直接运行本脚本会更新当前报告目录中的分析产物。
"""Append source-verified skill diagnosis and assistant sample review."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

report = Path(__file__).resolve().parent
repo = next(parent for parent in report.parents if (parent / "pyproject.toml").is_file())


def read_json(path):
    # 接收 JSON 路径，读取 UTF-8 文件并返回解析后的数据。
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    # 接收文件路径，按原始字节计算并返回 SHA-256 指纹，用于确认技能与证据的身份。
    return hashlib.sha256(path.read_bytes()).hexdigest()


# 先核对报告的草稿状态和所有已记录的来源指纹，再读取可追加的批注成果。
inventory_path = report / "inventory.json"
inventory = read_json(inventory_path)
assert inventory["status"] == "model_assisted_draft"
assert inventory["human_review_status"] == "pending_member_c_review"
preserved = read_json(report / "source-sha256.json")["files"]
for relative, expected in preserved.items():
    assert sha256(repo / relative) == expected
rows_by_dataset = {}
for dataset in ("searchqa", "hotpotqa"):
    with (report / f"{dataset}-annotated-failures.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows_by_dataset[dataset] = (fields, list(reader))
specs = read_json(report / "skill-diagnosis-input.json")
skill_records = []
markdown = [
    "", "## 技能级诊断初稿", "",
    "以下是归档技能文本、开发错误及响应的证据对照。观察、局限假设和无法确认项分别列出，身份为 model_assisted_draft。技能中声明的节点和工作流表示提示结构，缺少独立的逐节点执行追踪时，只能据此描述文本结构。",
    "",
    "| 数据集 / seed | 技能 SHA 前12位 | 开发 EM=0 / 分母 | 节点 / 工作流 |",
    "|---|---|---:|---:|",
]
source_inventory = read_json(repo / inventory["source_report"] / "inventory.json")
# 逐个核对数据集与种子实际评估的技能，提取节点、工作流、原文和代表性错误。
for spec in specs:
    dataset = spec["dataset"]
    seed = spec["seed"]
    rows = [row for row in rows_by_dataset[dataset][1] if row["seed"] == seed]
    run = (repo / rows[0]["predictions_path"]).parent
    skill_id = rows[0]["skill_id"]
    assert all(row["skill_id"] == skill_id for row in rows)
    matches = [path for path in (run / "skills").rglob("*") if path.is_file() and sha256(path) == skill_id]
    assert len(matches) == 1
    path = matches[0]
    relative = path.relative_to(repo).as_posix()
    preserved[relative] = sha256(path)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    node_match = re.search(r"(?m)^## Node Lists\s*$", text)
    graph_match = re.search(r"(?m)^## Task Graphs\s*$", text)
    assert node_match and graph_match
    node_count = len(re.findall(r"(?m)^### ", text[node_match.end():graph_match.start()]))
    graph_count = len(re.findall(r"(?m)^### ", text[graph_match.end():]))
    principles = re.search(r"(?ms)^### General Principles\s*\n(.*?)(?=^#{1,3} |\Z)", text)
    quoted = []
    for term in spec["quote_terms"]:
        for number, line in enumerate(lines, start=1):
            if (term.startswith("#") and line.strip() == term) or (not term.startswith("#") and term.lower() in line.lower()):
                quoted.append({"line": number, "text": line.strip()})
                break
    evidence_cases = []
    for sample_id in spec["case_ids"]:
        row = next(row for row in rows if row["id"] == sample_id)
        evidence_cases.append({
            "id": sample_id, "seed": seed, "classification": row["classification"],
            "question": row["question"], "predicted_answer": row["predicted_answer"],
            "gold_answers": json.loads(row["gold_answers"]), "em": float(row["em"]), "f1": float(row["f1"]),
            "result_path": row["result_path"], "response_path": row["response_path"],
        })
    denominator = source_inventory["datasets"][dataset]["by_seed"][seed]["denominator"]
    record = {
        **spec, "skill_path": relative, "skill_sha256": skill_id, "line_quotes": quoted,
        "node_headings": node_count, "workflow_headings": graph_count,
        "general_principles_empty": principles is not None and not principles.group(1).strip(),
        "failure_rows": len(rows), "denominator": denominator, "evidence_cases": evidence_cases,
        "analysis_origin": "model_assisted_draft", "C_owner": "member C",
        "human_review_status": "pending_member_c_review",
    }
    skill_records.append(record)
    markdown.append(f"| {dataset} / {seed} | {skill_id[:12]} | {len(rows)} / {denominator} | {node_count} / {graph_count} |")
for record in skill_records:
    markdown += ["", f"### {record['dataset']} seed {record['seed']}", ""]
    markdown.append(f"技能原件 {record['skill_path']}，SHA-256 为 {record['skill_sha256']}。")
    for quote in record["line_quotes"]:
        markdown.append(f"- 第 {quote['line']} 行原文 {quote['text']}")
    markdown.append("")
    markdown.append("**观察**")
    markdown.extend("- " + text for text in record["observations"])
    markdown.append("")
    markdown.append("**局限假设**")
    markdown.extend("- " + text for text in record["hypotheses"])
    markdown.append("")
    markdown.append("**无法确认**")
    markdown.extend("- " + text for text in record["unconfirmed"])
    markdown.append("")
    cases = "，".join(f"{case['id']}（{case['predicted_answer']}）" for case in record["evidence_cases"])
    markdown.append("开发证据 " + cases + "。逐题 result/response 路径见 skill-diagnosis.json 和 CSV。")
skill_output = {
    "status": "model_assisted_draft", "human_review_status": "pending_member_c_review",
    "C_owner": "member C", "skill_records": skill_records,
    "unique_skill_hashes": len({record["skill_sha256"] for record in skill_records}),
}
with (report / "skill-diagnosis.json").open("x", encoding="utf-8") as handle:
    json.dump(skill_output, handle, indent=2, ensure_ascii=False)
    handle.write("\n")
review = read_json(report / "assistant-crosscheck.json")
sample = read_json(report / "review-sample.json")
# 用数据集、问题和种子共同识别抽查行，确保复核意见指向正确的预测记录。
sample_keys = {(row["dataset"], row["id"], row["seed"]) for row in sample["rows"]}
assert len(sample_keys) == review["sample_rows"] == 20
adjusted_id = "5a747a1655429929fddd8442"
for dataset, (fields, rows) in rows_by_dataset.items():
    for row in rows:
        key = (row["dataset"], row["id"], row["seed"])
        row["assistant_crosscheck_status"] = "reviewed_model_assisted_sample" if key in sample_keys else "not_sampled"
    with (report / f"{dataset}-annotated-failures.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
lookup = {(row["dataset"], row["id"], row["seed"]): row for fields, rows in rows_by_dataset.values() for row in rows}
for row in sample["rows"]:
    current = lookup[(row["dataset"], row["id"], row["seed"])]
    row["classification"] = current["classification"]
    row["diagnosis"] = current["diagnosis"]
    row["review_outcome"] = "adjusted_after_assistant_review" if row["id"] == adjusted_id else "classification_agreed"
sample["status"] = "reviewed_model_assisted_sample"
sample["human_review_status"] = "pending_member_c_review"
with (report / "review-sample.json").open("w", encoding="utf-8") as handle:
    json.dump(sample, handle, indent=2, ensure_ascii=False)
    handle.write("\n")
analysis = (report / "analysis.md").read_text(encoding="utf-8")
analysis = analysis.replace(
    "review-sample.json 列出 20 行请求另一助手抽查，助手抽查不替代 C 的人工签字。",
    "另一助手已对 review-sample.json 的 20 行、8 道题核原开发证据。17 行分类一致，3 行 England/in England 收紧为参考字符串范围差异候选，Nicholas 三行诊断也按实际响应修正文案。抽样为定向选择，助手核查不代表人类一致性或 C 已签字。"
)
analysis += "\n".join(markdown) + "\n"
(report / "analysis.md").write_text(analysis, encoding="utf-8")
for relative, expected in preserved.items():
    assert sha256(repo / relative) == expected
with (report / "source-sha256.json").open("w", encoding="utf-8") as handle:
    json.dump({"files": preserved}, handle, indent=2, ensure_ascii=False)
    handle.write("\n")
inventory["source_preservation"]["files"] = len(preserved)
inventory["source_preservation"]["before_after_sha256_equal"] = True
inventory["assistant_crosscheck_status"] = "reviewed_model_assisted_sample"
inventory["assistant_crosscheck"] = {
    "sample_rows": 20, "unique_questions": 8, "classification_agree_rows": 17,
    "classification_adjust_rows": 3, "source": "assistant-crosscheck.json",
    "human_review_status": "pending_member_c_review",
}
inventory["skill_level_diagnosis"] = {
    "records": len(skill_records), "unique_skill_hashes": skill_output["unique_skill_hashes"],
    "status": "model_assisted_draft", "source": "skill-diagnosis.json",
    "observations_hypotheses_unknowns_separate": True,
}
inventory["output_files"] = {
    path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
    for path in sorted(report.iterdir()) if path.is_file() and path.name != "inventory.json"
}
with inventory_path.open("w", encoding="utf-8") as handle:
    json.dump(inventory, handle, indent=2, ensure_ascii=False)
    handle.write("\n")
print(json.dumps({
    "skill_diagnosis_records": len(skill_records), "unique_skills": skill_output["unique_skill_hashes"],
    "preserved_files": len(preserved), "crosschecked_rows": 20,
    "shared_candidates": {name: (report / name).stat().st_size for name in ("analysis.md","taxonomy.json","inventory.json")},
}, ensure_ascii=True))
