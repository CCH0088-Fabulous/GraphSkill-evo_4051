# 离线重建训练反馈怎样进入真实变异的三个案例。用保存的评分、选择事件、模型调用和父子技能核对证据链。

"""Build evidence-linked mechanism cases from completed training/validation records."""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from repro.artifacts.report_directory import staged_report
from repro.datasets.io import load_split
from repro.evaluation.development_audit import _audit_predictions
from repro.evaluation.development_replay import replay
from repro.selectors.coverage import feedback_signal
from repro.config import load_config, resolve_path
from repro.integration.source import verify_upstream

ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / "config.yaml").is_file() and (parent / "src/repro").is_dir())
OUTPUT_BASE = ROOT / "outputs/exploration/reports/mechanism-analysis"
CASE_SPECS = (
    ("beneficial-format", "seed-2-improved", 3, "g0003_i0000"),
    ("degraded-graph", "seed-2-improved", 3, "g0003_i0001"),
    ("beneficial-reorder", "seed-1-improved", 1, "g0001_i0001"),
)

def read_json(path):
    # 接收 JSON 路径，读取原始字节，返回解析后的 JSON 数据。
    return json.loads(path.read_bytes())

def read_rows(path):
    # 接收 JSONL 路径，按原顺序返回非空行的记录列表。
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def sha(path):
    # 接收文件路径，返回原始字节的 SHA-256，用于核查输入和导出副本。
    return hashlib.sha256(path.read_bytes()).hexdigest()

def relative(path):
    # 接收一个路径，优先返回仓库相对路径，仓库之外则返回原路径字符串。
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)

def write_json(path, value):
    # 接收输出路径和数据，写入新 JSON 文件，拒绝覆盖已经存在的文件。
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

def copy_original(source, destination):
    # 接收源文件和目标路径，逐字节复制到新文件，并在结束时校验两份指纹。
    with destination.open("xb") as stream:
        stream.write(source.read_bytes())
    if sha(source) != sha(destination):
        raise ValueError("Copied source differs: " + str(source))

def run_path(recorded):
    # 接收旧运行记录中的路径，把归档位置映射到当前探索目录，返回核过边界的路径。
    suffix = recorded.replace("\\", "/").split("/outputs/", 1)[1]
    path = ROOT / "outputs/exploration" / suffix
    if not path.resolve().is_relative_to((ROOT / "outputs/exploration").resolve()):
        raise ValueError("Run path escapes exploration")
    return path

def evaluation_id(recorded):
    # 接收旧平台上的评估路径，取末尾六段组成与回放记录可对齐的标识。
    return "/".join(recorded.replace("\\", "/").split("/")[-6:])

def nonempty_lines(text):
    # 接收文本分行，过滤空白行并返回，便于描述技能段落的实际内容。
    return [line for line in text.splitlines() if line.strip()]

def skill_sections(text):
    # 接收技能正文，返回三类主要段落各自的指纹、小标题和非空行数。
    sections = {}
    for heading in ("Global Guidance", "Node Lists", "Task Graphs"):
        match = re.search(r"(?ms)^## " + re.escape(heading) + r"\s*\n(.*?)(?=^## |\Z)", text)
        body = match.group(1) if match else ""
        sections[heading] = {
            "sha256": hashlib.sha256(body.encode()).hexdigest(),
            "subheadings": re.findall(r"(?m)^### (.+)$", body),
            "nonempty_lines": len(nonempty_lines(body)),
        }
    return sections

def pinned_graph_skill():
    # 确认导入的技能操作模块来自指定上游目录，校验通过后返回模块对象。
    verify_upstream()
    from graphskillevo import graph_skill

    expected = ROOT / "third_party/GraphSkillEvo/graphskillevo/graph_skill.py"
    if Path(graph_skill.__file__).resolve() != expected.resolve():
        raise RuntimeError("Imported graph_skill differs from the pinned source")
    return graph_skill


def main():
    # 读取可选数据与输出位置，在同级临时目录重建案例，成功后发布并打印路径和统计。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="SearchQA split directory (default: searchqa.course)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        output = args.output.resolve()
        if output.parent != OUTPUT_BASE.resolve():
            raise ValueError("Output must be a direct mechanism-analysis child")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6]
        output = OUTPUT_BASE / stamp
    allowed = ("generate.py", "generation-attempts.json") if args.output else ()
    with staged_report(output, prepared_files=allowed) as staging:
        if (staging / "generate.py").exists() and sha(staging / "generate.py") != sha(Path(__file__)):
            raise ValueError("The prepared directory contains a different generator")
        result = generate(staging, args.data_root)
    print(json.dumps({"report": relative(output), **result}))


def verify_development_splits(data_root, runs, before):
    # 接收本地数据目录、原始运行和事前指纹。校验两套开发分区对所有运行均一致。
    local = read_json(data_root / "split_manifest.json")
    for run in runs:
        frozen = read_json(run / "data_manifest.json")
        for split in ("train", "val"):
            actual = before[relative(data_root / f"{split}.jsonl")]
            if (actual != frozen["splits"][split]["sha256"]
                    or actual != local["splits"][split]["sha256"]):
                raise ValueError(f"{split}.jsonl checksum differs from the frozen split for {run}")


def case_operation(run, case_id, generation_number, child_id):
    # 接收运行、案例名、代数和子技能标识，确认对应父子图都存在，返回代记录和具体操作。
    history = read_rows(run / "history.jsonl")
    generation = next(row for row in history if row["generation"] == generation_number)
    operation = next(row for row in generation["operator_records"] if row["child_id"] == child_id)
    parent_id = operation["selected_parents"][0]["id"]
    for role, skill_id in (("parent", parent_id), ("child", child_id)):
        graph = run / "graphs" / f"{skill_id}.mmd"
        if not graph.is_file():
            raise FileNotFoundError(f"Missing {role} graph for {case_id}: {graph}")
    return generation, operation


def generate(output, data_root):
    # 接收报告工作目录和可选数据根路径，核对开发原件、回放、评分和父子变化。
    # 写出三例及逐批统计和证据清单，返回生成结果摘要。
    graph_skill = pinned_graph_skill()
    config = load_config(ROOT / "config.yaml", presets=["course", "searchqa.course"])
    data_root = (data_root or resolve_path(config["data"]["split_dir"])).resolve()
    index_path = ROOT / "outputs/exploration/summary/searchqa-dev-ablation-dec02/results.json"
    entries = read_json(index_path)["development"]
    runs = {label: run_path(entry["evolution"]) for label, entry in entries.items()}
    sources = {index_path, ROOT / "src/repro/evaluation/development_replay.py",
               ROOT / "src/repro/evaluation/development_audit.py",
               ROOT / "src/repro/selectors/coverage.py", ROOT / "src/repro/selectors/original.py",
               ROOT / "third_party/GraphSkillEvo/graphskillevo/graph_skill.py",
               ROOT / "third_party/GraphSkillEvo/graphskillevo/operators.py"}
    for run in runs.values():
        for filename in ("config.json", "run_summary.json", "data_manifest.json", "predictions.jsonl",
                         "events.jsonl", "history.jsonl", "skills.jsonl", "calls.jsonl",
                         "model_identity.json", "source.json"):
            sources.add(run / filename)
    selected_runs = {runs[spec[1]] for spec in CASE_SPECS}
    for run in selected_runs:
        sources.update((run / "skills").glob("*.md"))
        sources.update((run / "graphs").glob("*.mmd"))
        sources.update((run / "operators").glob("*.json"))
    sources.update(data_root / name for name in ("train.jsonl", "val.jsonl", "split_manifest.json"))
    missing = [path for path in sorted(sources) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} source files; first missing: {missing[0]}")
    before = {relative(path): sha(path) for path in sorted(sources)}
    # 所有运行应读取相同的开发题和上下文，再把选样变化与已有的训练评分连接。
    verify_development_splits(data_root, runs.values(), before)
    operations = {case: case_operation(runs[label], case, number, child)
                  for case, label, number, child in CASE_SPECS}
    examples = {split: {example.id: example for example in load_split(data_root, split, "searchqa")}
                for split in ("train", "val")}
    replayed = {label: replay(run) for label, run in runs.items()}
    if not (output / "generate.py").exists():
        copy_original(Path(__file__), output / "generate.py")
    selection_rows = []
    counts = {}
    for label, trace in replayed.items():
        counter = {"batches": len(trace["batches"]), "membership_changed": 0, "order_only": 0,
                   "unchanged": 0, "used_by_mutation": 0, "unused_by_mutation": 0,
                   "membership_changed_used": 0, "order_only_used": 0}
        for batch in trace["batches"]:
            actual = batch["actual_selected_ids"]
            baseline = batch["selected_ids"]["original"]
            changed = set(actual) != set(baseline)
            # 分别记录题目集合变化和仅顺序变化，并确认这批反馈是否真的用于已生成的变异。
            reordered = not changed and actual != baseline
            mode = "membership_change" if changed else "order_only" if reordered else "unchanged"
            used = bool(batch["observed_mutations"])
            counter["membership_changed"] += changed
            counter["order_only"] += reordered
            counter["unchanged"] += actual == baseline
            counter["used_by_mutation"] += used
            counter["unused_by_mutation"] += not used
            counter["membership_changed_used"] += changed and used
            counter["order_only_used"] += reordered and used
            selection_rows.append({
                "group": label, "selector": trace["selector"], "seed": trace["seed"],
                "evaluation_id": batch["evaluation_id"], "failure_count": batch["failure_count"],
                "selection_mode": mode, "used_by_mutation": used,
                "successful_mutation_children": len(batch["observed_mutations"]),
                "actual_selected_ids": json.dumps(actual), "original_selected_ids": json.dumps(baseline),
            })
        counts[label] = counter
    cases = []
    for case_id, label, generation_number, child_id in CASE_SPECS:
        run = runs[label]
        config = read_json(run / "config.json")
        manifest = read_json(run / "data_manifest.json")
        generation, operation = operations[case_id]
        parent = operation["selected_parents"][0]
        parent_id = parent["id"]
        train_evaluation = evaluation_id(parent["train_eval_dir"])
        batch = next(row for row in replayed[label]["batches"] if row["evaluation_id"] == train_evaluation)
        observed = next(row for row in batch["observed_mutations"] if row["child"] == child_id)
        predictions = read_rows(run / "predictions.jsonl")
        training = [row for row in predictions if row["split"] == "train"
                    and row["evaluation_id"] == train_evaluation]
        parent_val_id = evaluation_id(parent["val_eval_dir"])
        child = next(row for row in generation["offspring"] if row["id"] == child_id)
        child_val_id = evaluation_id(child["val_eval_dir"])
        parent_validation = [row for row in predictions if row["split"] == "val"
                             and row["evaluation_id"] == parent_val_id]
        child_validation = [row for row in predictions if row["split"] == "val"
                            and row["evaluation_id"] == child_val_id]
        train_score = _audit_predictions(training, manifest, examples, config, validation=False)
        parent_score = _audit_predictions(parent_validation, manifest, examples, config, validation=True)
        child_score = _audit_predictions(child_validation, manifest, examples, config, validation=True)
        if len(training) != 15 or abs(parent_score["em"] - parent["val_hard"]) > 1e-10:
            raise ValueError("Parent training/validation evidence differs")
        if abs(child_score["em"] - child["val_hard"]) > 1e-10:
            raise ValueError("Child validation score differs")
        selected = batch["actual_selected_ids"]
        failures = [row for row in training if row["em"] == 0]
        if len(failures) != batch["failure_count"] or not set(selected) <= {row["id"] for row in failures}:
            raise ValueError("Selected feedback is outside the observed failure pool")
        case_directory = output / "cases" / case_id
        case_directory.mkdir(parents=True, exist_ok=False)
        pool = [{key: row[key] for key in ("id", "question", "gold_answers", "predicted_answer", "em", "f1", "status")}
                | {"signal": feedback_signal(row), "selected_position": selected.index(row["id"]) + 1
                   if row["id"] in selected else None}
                for row in failures]
        write_json(case_directory / "failure-pool.json", pool)
        parent_skill = run / "skills" / (parent_id + ".md")
        child_skill = run / "skills" / (child_id + ".md")
        parent_text = parent_skill.read_text()
        child_text = child_skill.read_text()
        candidate = operation["parsed"]["candidate_before_scope_enforcement"]
        scope = operation["parsed"]["scope_enforcement"]
        adopt = graph_skill.adopt_other if scope == "other" else graph_skill.adopt_graph
        adopted = adopt(parent_text, candidate)
        if adopted.encode("utf-8") != child_skill.read_bytes():
            raise ValueError("Replaying the pinned scope enforcement does not reproduce archived child bytes")
        (case_directory / "candidate-before-scope.md").write_text(candidate, encoding="utf-8")
        copy_original(parent_skill, case_directory / "parent-skill.md")
        copy_original(child_skill, case_directory / "child-skill.md")
        diff = "\n".join(difflib.unified_diff(parent_text.splitlines(), child_text.splitlines(),
                                             fromfile=parent_id, tofile=child_id, lineterm="")) + "\n"
        (case_directory / "skill-change.diff").write_text(diff, encoding="utf-8")
        for prefix, skill_id in (("parent", parent_id), ("child", child_id)):
            graph = run / "graphs" / (skill_id + ".mmd")
            copy_original(graph, case_directory / (prefix + "-graph.mmd"))
        calls = read_rows(run / "calls.jsonl")
        starts = {row["call_id"]: row for row in calls if row["event"] == "call_started"}
        finishes = {row["call_id"]: row for row in calls if row["event"] == "call_finished"}
        requests = []
        for request_path in sorted((run / "operators").glob("*.json")):
            request = read_json(request_path)
            if request["stage"] != "graphskillevo_graph_" + operation["operator"]:
                continue
            if request["user"] != operation["prompt"]:
                continue
            identifiers = re.findall(r"Trajectory\s+\d+\s+\(id=([^)]*)\)", request["user"])
            if identifiers != selected:
                raise ValueError("Actual optimizer request feedback order differs")
            matching_calls = [call_id for call_id, start in starts.items()
                              if start["role"] == "optimizer"
                              and start["metadata"].get("stage") == request["stage"]
                              and start["metadata"].get("phase") == request["phase"]
                              and start["metadata"].get("operator_attempt") == request["attempt"]]
            if len(matching_calls) != 1:
                raise ValueError("Optimizer request has no unique metered call")
            call_id = matching_calls[0]
            finish = finishes[call_id]
            if finish["status"] != "ok" or any(finish[key] != request["usage"][key]
                                               for key in ("prompt_tokens", "completion_tokens")):
                raise ValueError("Optimizer request usage differs from metered completion")
            copy_original(request_path, case_directory / request_path.name)
            requests.append({
                "source": relative(request_path), "report_copy": request_path.name, "sha256": sha(request_path),
                "stage": request["stage"], "phase": request["phase"], "operator_attempt": request["attempt"],
                "seed": request["seed"], "call_id": call_id,
                "selected_response": request["raw_response"] == operation["raw_response"],
                "usage": request["usage"], "finish_reason": request["finish_reason"],
                "output_truncated": request["output_truncated"],
            })
        if sum(row["selected_response"] for row in requests) != 1:
            raise ValueError("The successful archived response is not uniquely linked")
        prompt = operation["prompt"]
        parent_in_prompt = prompt.split("## Parent Skill\n", 1)[1].split("## Reflection Context", 1)[0]
        if nonempty_lines(parent_in_prompt.strip()) != nonempty_lines(parent_text.strip()):
            raise ValueError("Actual optimizer prompt contains another parent skill")
        (case_directory / "optimizer-user-prompt.txt").write_text(prompt, encoding="utf-8")
        parent_by_id = {row["id"]: row for row in parent_validation}
        child_by_id = {row["id"]: row for row in child_validation}
        if parent_by_id.keys() != child_by_id.keys():
            raise ValueError("Parent and child validation IDs differ")
        gained = [key for key in child_by_id if child_by_id[key]["em"] > parent_by_id[key]["em"]]
        lost = [key for key in child_by_id if child_by_id[key]["em"] < parent_by_id[key]["em"]]
        actual_set = set(selected)
        original = batch["selected_ids"]["original"]
        selection_mode = "membership_change" if actual_set != set(original) else (
            "order_only" if selected != original else "unchanged")
        sections_parent = skill_sections(parent_text)
        sections_child = skill_sections(child_text)
        case = {
            "case_id": case_id, "group": label, "seed": config["experiment"]["seed"],
            "selector": config["evolution"]["selector"], "generation": generation_number,
            "run": relative(run), "parent_id": parent_id, "child_id": child_id,
            "operator": operation["operator"], "parent_skill_sha256": sha(parent_skill),
            "child_skill_sha256": sha(child_skill), "training_evaluation_id": train_evaluation,
            "training_predictions": len(training), "training_em": train_score["em"],
            "failure_count": len(failures), "selected_ids_in_prompt_order": selected,
            "original_replay_ids": original, "selection_mode": selection_mode,
            "added_ids": [key for key in selected if key not in set(original)],
            "removed_ids": [key for key in original if key not in actual_set],
            "selection_hook_events_verified_by_replay": 2,
            "parent_used_in_actual_mutation": True, "operator_requests": requests,
            "retry_count": operation["retry_count"],
            "scope_enforcement": operation["parsed"].get("scope_enforcement"),
            "optimizer_candidate_sha256": hashlib.sha256(candidate.encode()).hexdigest(),
            "scope_enforcement_reproduces_archived_child_bytes": True,
            "scope_enforcement_function": "adopt_other" if scope == "other" else "adopt_graph",
            "section_changes": {name: {"changed": sections_parent[name]["sha256"] != sections_child[name]["sha256"],
                                       "parent": sections_parent[name], "child": sections_child[name]}
                                for name in sections_parent},
            "parent_validation": {"evaluation_id": parent_val_id, "n": 30, "em": parent_score["em"],
                                  "f1": parent_score["f1"], "correct": len(parent_score["correct_ids"])},
            "child_validation": {"evaluation_id": child_val_id, "n": 30, "em": child_score["em"],
                                 "f1": child_score["f1"], "correct": len(child_score["correct_ids"])},
            "delta_em_points": 100 * (child_score["em"] - parent_score["em"]),
            "delta_f1_points": 100 * (child_score["f1"] - parent_score["f1"]),
            "gained_validation_ids": gained, "lost_validation_ids": lost,
            "retained_in_generation_population": child_id in {row["id"] for row in generation["next_population"]},
            "retention_matches_replay": observed["retained"] == (child_id in {row["id"] for row in generation["next_population"]}),
            "final_selected_skill": sha(child_skill) == entries[label]["selected_skill"],
            "source_files": [relative(run / filename) for filename in
                             ("config.json", "history.jsonl", "predictions.jsonl", "events.jsonl", "calls.jsonl")],
            "split_scope": ["train", "val"], "model_requests_in_analysis": 0,
            "interpretation_scope": "observed historical mutation chain; selection-specific causality not isolated",
        }
        write_json(case_directory / "case.json", case)
        cases.append(case)
    after = {relative(path): sha(path) for path in sorted(sources)}
    if before != after:
        raise ValueError("Historical source artifacts changed during analysis")
    write_json(output / "source-sha256.json", before)
    with (output / "batch-selection.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selection_rows[0]))
        writer.writeheader()
        writer.writerows(selection_rows)
    report = {
        "schema_version": 1, "status": "complete", "scope": "SearchQA historical development only",
        "mechanical_verification": "passed", "research_analysis_status": "draft_pending_member_bc_review",
        "research_interpretation": "descriptive evidence chains, not an isolated causal effect estimate",
        "model_requests": 0, "split_scope": ["train", "val"],
        "case_count": len(cases), "cases": cases, "batch_counts": counts,
        "source_preservation": {"files": len(before), "before_after_sha256_equal": True},
        "generator": {"path": "generate.py", "sha256": sha(output / "generate.py")},
    }
    write_json(output / "case-index.json", report)
    (output / "README.md").write_text(build_readme(cases, counts), encoding="utf-8")
    return {"cases": len(cases), "source_files": len(before), "source_preserved": True, "model_requests": 0}

def build_readme(cases, counts):
    # 接收案例记录和逐组统计，返回用于展示案例分数、反馈和解释边界的 Markdown 文本。
    rows = []
    names = {"beneficial-format": "\u6709\u76ca\u7684\u6307\u5bfc\u6587\u672c\u53d8\u5f02", "degraded-graph": "EM\u4e0b\u964d\u3001F1\u4e0a\u5347\u7684\u56fe\u7ed3\u6784\u53d8\u5f02",
             "beneficial-reorder": "\u7eaf\u91cd\u6392\u53cd\u9988\u7684\u6709\u76ca\u53d8\u5f02"}
    for case in cases:
        rows.append(
            f"| [{names[case['case_id']]}](cases/{case['case_id']}/case.json) | "
            f"{case['group']} / {case['child_id']} | {case['selection_mode']} | "
            f"{case['parent_validation']['correct']}/30 \u2192 {case['child_validation']['correct']}/30 | "
            f"{case['delta_em_points']:+.2f} | {case['delta_f1_points']:+.2f} | {'保留' if case['retained_in_generation_population'] else '淘汰'} |")
    total_batches = sum(row["batches"] for row in counts.values())
    changed = sum(row["membership_changed"] for row in counts.values())
    reordered = sum(row["order_only"] for row in counts.values())
    unused = sum(row["unused_by_mutation"] for row in counts.values())
    changed_used = sum(row["membership_changed_used"] for row in counts.values())
    reordered_used = sum(row["order_only_used"] for row in counts.values())
    return """# \u65e2\u6709\u5f00\u53d1\u53cd\u9988\u7684\u5b9e\u9645\u53d8\u5f02\u94fe

\u672c\u62a5\u544a\u662f\u5f85 B/C \u590d\u6838\u7684\u7814\u7a76\u5206\u6790\u521d\u7a3f\u3002\u673a\u68b0\u94fe\u6761\u3001\u6307\u6807\u5173\u8054\u548c\u6765\u6e90\u54c8\u5e0c\u9a8c\u8bc1\u901a\u8fc7\u3002\u62a5\u544a\u8bfb\u53d6 seed 1\u30012 \u56db\u7b56\u7565\u7684\u65e2\u6709 SearchQA train/val \u539f\u4ef6\u3002\u4e09\u4e2a\u6848\u4f8b\u5747\u6765\u81ea Dec02 improved \u8fd0\u884c\uff0c\u6750\u6599\u9009\u62e9\u4f9d\u636e\u8bad\u7ec3\u53cd\u9988\u548c\u5019\u9009\u9a8c\u8bc1\u8bb0\u5f55\u3002\u751f\u6210\u65f6\u6a21\u578b\u8bf7\u6c42\u4e3a 0\uff0c\u6765\u6e90\u6587\u4ef6\u524d\u540e SHA-256 \u4e00\u81f4\u3002\u6848\u4f8b\u7d22\u5f15\u89c1 [case-index.json](case-index.json)\uff0c\u9010\u6587\u4ef6\u6765\u6e90\u6821\u9a8c\u89c1 [source-sha256.json](source-sha256.json)\u3002

## \u6848\u4f8b\u5165\u53e3

| \u6848\u4f8b | \u8fd0\u884c\u4e0e\u5b50\u4ee3 | \u76f8\u5bf9\u540c\u7236\u4ee3\u539f\u89c4\u5219\u56de\u653e | \u7236\u4ee3\u5230\u5b50\u4ee3\u9a8c\u8bc1 EM | EM \u767e\u5206\u70b9\u53d8\u5316 | F1 \u767e\u5206\u70b9\u53d8\u5316 | \u5f53\u8f6e\u51b3\u5b9a |
|---|---|---|---|---:|---:|---|
""" + "\n".join(rows) + f"""

## \u53cd\u9988\u9009\u62e9\u662f\u5426\u771f\u7684\u8fdb\u5165\u53d8\u5f02

\u516b\u7ec4\u5171\u6709 {total_batches} \u4e2a\u8bad\u7ec3\u8bc4\u5206\u6279\u6b21\uff0c\u5176\u4e2d\u76f8\u5bf9\u540c\u7236\u4ee3\u3001\u540c\u6279\u9884\u6d4b\u7684\u539f\u89c4\u5219\u56de\u653e\u6709 {changed} \u6279\u6362\u9898\u3001{reordered} \u6279\u4ec5\u91cd\u6392\u3002{unused} \u6279\u6ca1\u6709\u5bf9\u5e94\u6210\u529f\u89e3\u6790\u7684 mutation \u5b50\u4ee3\u3002\u6362\u9898\u6279\u4e2d {changed_used} \u6279\u5b9e\u9645\u8fdb\u5165 mutation\uff0c\u4ec5\u91cd\u6392\u6279\u4e2d {reordered_used} \u6279\u5b9e\u9645\u8fdb\u5165 mutation\u3002\u9010\u6279\u8bb0\u5f55\u89c1 [batch-selection.csv](batch-selection.csv)\u3002\u8fd9\u91cc\u7684\u672a\u8fdb\u5165\u53d8\u5f02\u6309 history \u7684 selected_parents \u4e0e\u5b9e\u9645\u5b50\u4ee3\u5173\u8054\u5b9a\u4e49\uff0c\u4fdd\u7559\u8fd9\u4e00\u5206\u6bcd\u53ef\u907f\u514d\u628a\u6bcf\u6b21\u9009\u9898\u53d8\u5316\u90fd\u89e3\u91ca\u4e3a\u6709\u6548\u5e72\u9884\u3002

\u6bcf\u4e2a\u6848\u4f8b\u4fdd\u5b58\u7236\u6280\u80fd\u3001\u5f53\u65f6\u5b8c\u6574\u8bad\u7ec3\u5931\u8d25\u6c60\u3001\u9009\u4e2d ID \u4e0e\u987a\u5e8f\u3001\u5b9e\u9645\u4f18\u5316\u5668\u8bf7\u6c42\u548c\u8ba1\u91cf call_id\u3001\u7236\u5b50\u6280\u80fd diff\u3001\u5019\u9009\u5185\u90e8\u56fe\u3001\u56fa\u5b9a 30 \u9053\u9a8c\u8bc1\u9898\u7684\u5206\u6570\u53d8\u5316\u53ca history \u4fdd\u7559\u51b3\u5b9a\u3002\u8bf7\u6c42\u4e2d\u7684 Trajectory ID \u987a\u5e8f\u4e0e\u4e24\u6b21\u9009\u62e9 hook \u4e8b\u4ef6\u6838\u5bf9\u4e00\u81f4\u3002\u5019\u9009\u5148\u7ecf\u8fc7\u9501\u5b9a\u4e0a\u6e38\u7684 adopt_other \u6216 adopt_graph \u7ea6\u675f\u540e\u843d\u76d8\u3002\u751f\u6210\u5668\u79bb\u7ebf\u91cd\u653e\u540c\u4e00\u7eaf\u6587\u672c\u51fd\u6570\uff0c\u7ed3\u679c\u4e0e\u5b9e\u9645\u5b50\u6280\u80fd\u9010\u5b57\u8282\u4e00\u81f4\u3002\u539f\u59cb\u63d0\u6848\u5355\u72ec\u4fdd\u5b58\u5728 candidate-before-scope.md\uff0c\u907f\u514d\u628a\u63d0\u6848\u4e2d\u88ab\u6062\u590d\u7684 Global Guidance \u5f53\u6210\u5b9e\u9645\u4fee\u6539\u3002

## \u540c\u7236\u4ee3\u4e0e\u540c\u53cd\u9988\u7684\u4e24\u79cd\u7ed3\u679c

seed 2 \u7b2c\u4e09\u8f6e\u4f7f\u7528\u7236\u4ee3 g0001_i0000\u300215 \u6761\u8bad\u7ec3\u9884\u6d4b\u4e2d 8 \u6761 EM=0\uff0c\u9009\u62e9\u5668\u5c06\u539f\u89c4\u5219\u4e2d\u7684 80437ec671f24947ba2ee4c4c40957b7 \u6362\u6210 bb9262401a7d4fddb761e356ac024c4c\uff0c\u53e6\u4e24\u6761 ID \u4e0e\u987a\u5e8f\u4fdd\u6301\u8be5\u6b21\u5b9e\u9645\u8bb0\u5f55\u3002

mutation_other \u5b50\u4ee3 g0003_i0000 \u7684\u9a8c\u8bc1 EM \u4ece 19/30 \u5230 22/30\uff0c\u5e76\u88ab\u4fdd\u7559\u3002\u5b9e\u9645\u53d8\u5316\u96c6\u4e2d\u5728 Global Guidance \u7684\u7cbe\u786e\u683c\u5f0f\u5339\u914d\u8981\u6c42\uff0c\u540c\u65f6\u76f4\u63a5\u4e3e\u51fa shanty\u3001George Bush\u3001Minsk \u7b49\u672c\u6b21\u8bad\u7ec3\u53cd\u9988\u4e2d\u7684\u5b9e\u4f53\u793a\u4f8b\u3002\u5176 Node Lists \u548c Task Graphs \u7ee7\u7eed\u4e3a\u7a7a\u3002\u8be5\u6b21\u53d8\u5f02\u6539\u5bf9 4 \u9053 val \u9898\u3001\u6539\u9519 1 \u9053\uff0cF1 \u4ece 71.11% \u5230 79.33%\u3002\u8be5\u89c2\u5bdf\u652f\u6301\u63cf\u8ff0\u6307\u5bfc\u6587\u672c\u53d1\u751f\u4e86\u4f55\u79cd\u4fee\u6539\uff0c\u8bad\u7ec3\u793a\u4f8b\u5177\u4f53\u5316\u4e0e\u66f4\u4e00\u822c\u683c\u5f0f\u89c4\u5219\u5404\u81ea\u7684\u4f5c\u7528\u4ecd\u9700\u4fdd\u6301\u89e3\u91ca\u8fb9\u754c\u3002

mutation_graph \u5b50\u4ee3 g0003_i0001 \u4f7f\u7528\u540c\u4e00\u7236\u4ee3\u3001\u540c\u4e00\u53cd\u9988\uff0c\u9a8c\u8bc1 EM \u4ece 19/30 \u5230 18/30\uff0c\u5e76\u88ab\u6dd8\u6c70\u3002\u5b9e\u9645\u6863\u6848\u663e\u793a Global Guidance \u4fdd\u6301\u7236\u4ee3\u5185\u5bb9\uff0c\u65b0\u589e Locate Entities\u3001Filter Candidates\u3001Format Final Answer \u4e09\u4e2a\u8282\u70b9\u53ca Direct Extraction\u3001List Parsing \u4e24\u4e2a\u5de5\u4f5c\u6d41\u3002\u672c\u4f8b F1 \u4ece 71.11% \u5230 73.78%\uff0c\u6539\u5bf9 1 \u9053 val \u9898\u3001\u6539\u9519 2 \u9053\uff0cEM\u4e0b\u964d\u7684\u8868\u8ff0\u7279\u6307\u7528\u4e8e\u5019\u9009\u9009\u62e9\u7684 EM\u3002\u8be5\u5019\u9009\u7ecf\u8fc7\u4e09\u6b21\u5df2\u8ba1\u91cf\u8bf7\u6c42\uff0c\u5176\u4e2d\u4e24\u6b21\u91cd\u8bd5\uff0c\u6700\u7ec8\u54cd\u5e94\u4e0e history \u9010\u5b57\u5339\u914d\u3002\u5b8c\u6574\u8bf7\u6c42\u548c\u91cd\u8bd5 token \u5747\u5728\u6848\u4f8b\u6587\u4ef6\u4e2d\u4fdd\u7559\u3002

\u540c\u4e00\u53cd\u9988\u4ea7\u751f\u6709\u76ca\u548c\u9000\u5316\u5b50\u4ee3\uff0c\u8bf4\u660e\u89c2\u5bdf\u5230\u7684\u9009\u9898\u53d8\u5316\u3001\u7b97\u5b50\u3001\u751f\u6210\u5185\u5bb9\u4e0e\u9a8c\u8bc1\u4fdd\u7559\u9700\u8981\u9010\u73af\u8282\u8bf4\u660e\u3002\u4e24\u4e2a\u7b97\u5b50\u751f\u6210\u4e0d\u540c\u5185\u5bb9\uff0c\u8fd9\u7ec4\u89c2\u5bdf\u6ca1\u6709\u5355\u72ec\u9694\u79bb\u9009\u62e9\u5668\u7684\u56e0\u679c\u6548\u5e94\u3002

## \u53ea\u91cd\u6392\u4e5f\u9700\u8981\u5982\u5b9e\u8bb0\u5f55

seed 1 \u7b2c\u4e00\u8f6e improved \u7684\u4e09\u6761\u9009\u4e2d ID \u96c6\u5408\u4e0e\u540c\u7236\u4ee3\u539f\u89c4\u5219\u56de\u653e\u76f8\u540c\uff0c\u987a\u5e8f\u53d1\u751f\u53d8\u5316\u3002mutation_graph \u5b50\u4ee3 g0001_i0001 \u5c06\u7a7a\u8282\u70b9\u4e0e\u4efb\u52a1\u56fe\u6269\u5c55\u4e3a\u56db\u4e2a\u8282\u70b9\u3001\u4e24\u4e2a\u5de5\u4f5c\u6d41\uff0c\u9a8c\u8bc1\u4ece 19/30 \u5230 23/30\u5e76\u88ab\u4fdd\u7559\u3002\u8be5\u6848\u4f8b\u7684\u771f\u5b9e\u5e72\u9884\u5c5e\u4e8e\u987a\u5e8f\u53d8\u5316\uff0c\u62a5\u544a\u4fdd\u7559\u8fd9\u4e00\u7c7b\u522b\uff0c\u907f\u514d\u5199\u6210\u65b0\u589e\u4e86\u4e0d\u540c\u8bad\u7ec3\u6848\u4f8b\u3002

## \u4f7f\u7528\u4e0e\u590d\u6838

\u6240\u6709 case.json \u4e2d\u7684 gained_validation_ids\u3001lost_validation_ids \u548c\u5206\u5dee\u6765\u81ea\u540c\u4e00\u56fa\u5b9a 30 \u9053 val ID\u3002\u8bad\u7ec3\u5931\u8d25\u6c60\u4f4d\u4e8e\u5404\u6848\u4f8b\u7684 failure-pool.json\u3002\u5b9e\u9645\u63d0\u793a\u4e3a optimizer-user-prompt.txt\uff0c\u539f\u59cb\u8bf7\u6c42 JSON \u5305\u62ec\u6210\u529f\u54cd\u5e94\u4e0e\u76f8\u5173\u91cd\u8bd5\u3002\u5185\u90e8\u56fe\u662f\u6280\u80fd\u58f0\u660e\u7684\u6d41\u7a0b\uff0c\u5f53\u524d\u95ee\u7b54\u5b9e\u73b0\u901a\u8fc7\u4e00\u6b21\u751f\u6210\u4f7f\u7528\u6280\u80fd\u63d0\u793a\uff0c\u8282\u70b9\u56fe\u4e0d\u4ee3\u8868\u5df2\u89c2\u6d4b\u5230\u9010\u8282\u70b9\u6267\u884c\u3002

\u8fd0\u884c\u672c\u76ee\u5f55 generate.py \u4f1a\u5728 mechanism-analysis \u4e0b\u521b\u5efa\u65b0\u7684\u72ec\u7acb\u62a5\u544a\u76ee\u5f55\u3002\u5df2\u6709\u539f\u4ef6\u901a\u8fc7\u53ea\u8bfb\u8def\u5f84\u5f15\u7528\uff0c\u6765\u6e90\u8eab\u4efd\u3001\u6307\u6807\u91cd\u7b97\u4e0e\u8bf7\u6c42\u5230\u54cd\u5e94\u7684\u5173\u8054\u5728\u751f\u6210\u65f6\u6821\u9a8c\u3002\u7814\u7a76\u7ed3\u8bba\u4ecd\u9700\u540c\u65f6\u8003\u8651\u9a8c\u8bc1\u9009\u4f18\u3001\u4e24\u4e2a\u79cd\u5b50\u590d\u7528\u56fa\u5b9a\u9898\u96c6\u548c\u751f\u6210\u968f\u673a\u6027\u3002
"""

if __name__ == "__main__":
    main()
