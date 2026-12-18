# 审计固定 50 题的原方法与改进方法对照。检查冻结资料、逐题预测、请求与账本，然后生成配对结果和成本表。
# 评分源码按原始字节核验，复核历史批次需使用与该批次匹配的源码版本。
"""Audit a frozen original/combined fixed-subset recheck without model requests."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from repro.config import PROJECT_ROOT
from repro.datasets.io import example_from_record
from repro.evaluation.metrics import evaluate
from repro.integration.qa_adapter import build_prompts

_EXECUTION_FILES = (
    "src/repro/evaluation/metrics.py",
    "src/repro/integration/qa_adapter.py",
    "src/repro/inference/client.py",
    "src/repro/serving/model.py",
    "src/repro/serving/app.py",
)
_MODEL_FIELDS = ("fingerprint_sha256", "precision", "attention_implementation", "device")


def _require(condition, message):
    # 接收校验条件和错误说明。条件失败就抛出异常，条件成立则直接返回。
    if not condition:
        raise ValueError(message)


def _hash(path):
    # 接收文件路径，按文件原始字节计算并返回 SHA-256 指纹。
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path, evidence):
    # 接收 JSON 路径与证据索引，记录该文件的指纹，返回解析后的数据。
    path = Path(path).resolve()
    checksum = _hash(path)
    _require(str(path) not in evidence or evidence[str(path)] == checksum, f"Source changed: {path}")
    evidence[str(path)] = checksum
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path, evidence):
    # 接收 JSONL 路径与证据索引，记录文件指纹，返回所有非空行的记录列表。
    path = Path(path).resolve()
    checksum = _hash(path)
    _require(str(path) not in evidence or evidence[str(path)] == checksum, f"Source changed: {path}")
    evidence[str(path)] = checksum
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _close(left, right, message):
    # 接收两个数值和错误说明，以容差比较两数，超出容差时抛出异常。
    _require(math.isclose(left, right, abs_tol=1e-10), message)


def _percentile(values, fraction):
    # 接收样本值和分位比例，排序后用相邻样本线性插值，返回该分位值。
    ordered = sorted(values)
    # 分位点落在相邻下标之间时，用两侧样本值做线性插值。
    index = (len(ordered) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def paired_summary(runs, identifiers, *, resamples=5000, random_seed=4051):
    # 接收按种子、条件和题目索引的分数与 50 个冻结题目，另可指定重抽次数和种子。
    # 返回逐种子及平均主表、逐题配对行，以及按题重抽得到的 EM 差值区间。
    """Join actual predictions on seed/ID; bootstrap unique questions with both seeds."""
    # runs[(seed, condition)][question_id] = {em, f1}；四组必须对齐同一批 50 个 ID。
    _require(len(identifiers) == len(set(identifiers)) == 50, "Expected 50 unique fixed IDs")
    _require(
        set(runs) == {(seed, condition) for seed in (1, 2) for condition in ("original", "improved")},
        "Expected all four seed/condition runs",
    )
    points, pairs, differences = [], [], {}
    for seed in (1, 2):
        original, combined = runs[seed, "original"], runs[seed, "improved"]
        _require(set(original) == set(combined) == set(identifiers), "Prediction IDs do not align")
        cells = Counter()
        for identifier in identifiers:
            left, right = original[identifier], combined[identifier]
            _require(left["em"] in (0, 1) and right["em"] in (0, 1), "Nonbinary EM")
            _require(all(0 <= row["f1"] <= 1 for row in (left, right)), "F1 outside [0, 1]")
            # 四格的两个坐标依次为 original/combined 是否答对，同题配对后再统计得失。
            cells[int(left["em"]), int(right["em"])] += 1
            pairs.append(
                {
                    "seed": seed,
                    "question_id": identifier,
                    "original_em": left["em"],
                    "combined_em": right["em"],
                    "original_f1": left["f1"],
                    "combined_f1": right["f1"],
                    "delta_em_pp": 100 * (right["em"] - left["em"]),
                    "delta_f1_pp": 100 * (right["f1"] - left["f1"]),
                }
            )
        original_em = 100 * mean(original[key]["em"] for key in identifiers)
        combined_em = 100 * mean(combined[key]["em"] for key in identifiers)
        delta = combined_em - original_em
        gained, lost = cells[0, 1], cells[1, 0]
        _require(sum(cells.values()) == 50, "Four cells do not sum to 50")
        # 都对和都错相互抵消；净增正确题数除以 50，再换算为百分点。
        _close(delta, 100 * (gained - lost) / 50, "Four-cell delta differs")
        points.append(
            {
                "seed": seed,
                "n_unique_questions": 50,
                "n_prediction_records_per_condition": 50,
                "original_em_percent": original_em,
                "combined_em_percent": combined_em,
                "original_f1_percent": 100 * mean(original[key]["f1"] for key in identifiers),
                "combined_f1_percent": 100 * mean(combined[key]["f1"] for key in identifiers),
                "delta_em_pp": delta,
                "delta_f1_pp": 100 * mean(combined[key]["f1"] - original[key]["f1"] for key in identifiers),
                "both_correct": cells[1, 1],
                "only_combined_correct": gained,
                "only_original_correct": lost,
                "both_wrong": cells[0, 0],
                "four_cell_unit": "questions",
            }
        )
        # 各 seed 的差值向量共享 identifiers 顺序，便于随后按题跨 seed 平均。
        differences[seed] = [combined[key]["em"] - original[key]["em"] for key in identifiers]
    aggregate = {
        key: mean(row[key] for row in points)
        for key in points[0]
        if key not in {"seed", "n_unique_questions", "n_prediction_records_per_condition", "four_cell_unit"}
    }
    # 每个条件的两个 seed 共 100 条预测记录，重复使用同一批题，唯一题目数仍是 50。
    aggregate.update(
        seed="mean",
        n_unique_questions=50,
        n_prediction_records_per_condition=100,
        four_cell_unit="mean count per seed; two seeds reuse the same 50 questions",
    )
    # values 每项是一道题跨两个 seed 的平均 EM 差（百分点），保留题内相关性。
    values = [100 * mean(differences[seed][index] for seed in (1, 2)) for index in range(50)]
    generator = random.Random(random_seed)
    # 有放回抽 50 个题簇；不把同题的两个 seed 当作独立样本，也不重采样 seed。
    samples = [mean(generator.choices(values, k=50)) for _ in range(resamples)]
    # 区间反映给定这两个已观测 seed 的题目抽样不确定性，不能覆盖全部运行波动。
    interval = {
        "delta_em_pp": mean(values),
        "ci95_low_pp": _percentile(samples, 0.025),
        "ci95_high_pp": _percentile(samples, 0.975),
        "bootstrap_resamples": resamples,
        "bootstrap_seed": random_seed,
        "n_unique_questions": 50,
        "observed_seeds": [1, 2],
        "bootstrap_unit": "question_id carrying both seeds",
        "interval_scope": "sampling uncertainty conditional on these two observed seeds",
        "multiplicity_adjusted": False,
        "validation_selection_adjusted": False,
    }
    _close(interval["delta_em_pp"], aggregate["delta_em_pp"], "Bootstrap point estimate differs")
    return points + [aggregate], pairs, interval


def _ledger(path, summary, expected_ids, config, skill_sha, evidence):
    # 接收运行路径、摘要、预期题目、配置和技能指纹，校验每笔调用的身份、请求参数和用量。
    # 返回核对后的调用统计，以及成功请求按样本索引的消息。
    rows = _rows(path / "calls.jsonl", evidence)
    # 按调用编号配对开始和结束事件，先排除重复、遗漏和仍未完成的请求。
    started = {row["call_id"]: row for row in rows if row["event"] == "call_started"}
    finished = {row["call_id"]: row for row in rows if row["event"] == "call_finished"}
    _require(len(started) == sum(row["event"] == "call_started" for row in rows), "Duplicate call starts")
    _require(len(finished) == sum(row["event"] == "call_finished" for row in rows), "Duplicate call finishes")
    _require(started.keys() == finished.keys(), "Pending or unmatched metered calls")
    usage = summary["usage"]
    _require(len(started) == usage["calls"] == usage["completed_calls"], "Ledger count differs")
    _require(not usage["pending_calls"], "Pending calls in completed run")
    actual_ids, retries, successful = set(), 0, {}
    for identifier, row in finished.items():
        begin = started[identifier]
        metadata = row["metadata"]
        _require(row["role"] == begin["role"] == "target", "Non-QA model request in fixed-skill test")
        _require(metadata == begin["metadata"], "Request metadata changed")
        _require(metadata["sample_id"] in expected_ids, "Request used an unexpected test ID")
        _require(metadata["split"] == "test" and metadata["dataset"] == "searchqa", "Wrong request split")
        _require(metadata["skill_id"] == skill_sha, "Wrong requested skill")
        actual_ids.add(metadata["sample_id"])
        retries += int(metadata.get("http_attempt", 1) > 1)
        request = row["request"]
        model = config["model"]
        for key in ("model", "temperature", "top_p", "top_k", "seed"):
            expected = (
                model["name"]
                if key == "model"
                else config["experiment"]["seed"]
                if key == "seed"
                else model[key]
            )
            _require(request[key] == expected, f"Recorded generation parameter differs: {key}")
        _require(request["max_completion_tokens"] == model["max_completion_tokens"], "Token limit differs")
        _require(
            request["chat_template_kwargs"] == {"enable_thinking": model["enable_thinking"]},
            "Thinking mode differs",
        )
        if row["status"] == "ok":
            successful[metadata["sample_id"]] = request["messages"]
    _require(actual_ids == expected_ids, "Ledger misses fixed test questions")
    failed = sum(row["status"] != "ok" for row in finished.values())
    unknown = sum(
        row.get("prompt_tokens") is None or row.get("completion_tokens") is None for row in finished.values()
    )
    # 与摘要对账时既核计量数字，也单列未知用量次数，才能识别部分用量缺失。
    for key in ("prompt_tokens", "completion_tokens", "charged_completion_tokens"):
        total = sum(row.get(key) or 0 for row in finished.values())
        _require(total == usage[key], f"Ledger {key} differs")
    _require(
        failed == usage["failed_calls"] and unknown == usage["unknown_usage_calls"],
        "Failure or unknown-usage accounting differs",
    )
    _require(bool(usage["usage_complete"]) == (unknown == 0), "Usage completeness differs")
    return {
        "calls": len(started),
        "failed_calls": failed,
        "retry_calls": retries,
        "unknown_usage_calls": unknown,
        "pending_calls": 0,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "charged_completion_tokens": usage["charged_completion_tokens"],
        "usage_complete": usage["usage_complete"],
    }, successful


def _run(path, spec, plan, data, manifest, evidence):
    # 接收一条运行规格、冻结计划和数据，以及共用证据索引，复核原件身份、逐题答案及请求。
    # 返回同题 EM/F1、运行审计记录、模型设置和运行环境。
    summary = _read(path / "run_summary.json", evidence)
    config = _read(path / "config.json", evidence)
    identity = _read(path / "model_identity.json", evidence)
    source = _read(path / "source.json", evidence)
    environment = _read(path / "environment.json", evidence)
    _require(summary["status"] in {"completed", "completed_with_errors"}, "Incomplete comparison run")
    _require(
        summary["dataset"] == "searchqa" and summary["split"] == "test" and summary["n"] == 50,
        "Wrong comparison scope",
    )
    _require(
        summary["condition"] == spec["condition"] == config["experiment"]["condition"],
        "Condition label differs",
    )
    _require(
        config["experiment"]["seed"] == spec["seed"] and config["experiment"]["allow_test"],
        "Wrong seed or test-disabled evaluation",
    )
    _require(_read(path / "data_manifest.json", evidence) == manifest, "Run data manifest differs")
    _require(
        all(identity.get(key) == plan["model_identity"].get(key) for key in _MODEL_FIELDS),
        "Model identity differs from freeze",
    )
    skill = path / "skills/evaluated.md"
    _require(_hash(skill) == spec["skill_sha256"], "Evaluated skill hash differs")
    evidence[str(skill.resolve())] = _hash(skill)
    # 检查评分、提示和推理代码是否与运行归档记录的文件一致，然后使用原回答复评分。
    for filename in _EXECUTION_FILES:
        _require(
            source["project_python_sha256"].get(filename) == _hash(PROJECT_ROOT / filename),
            f"Inference/scorer source differs: {filename}",
        )
    records = _rows(path / "predictions.jsonl", evidence)
    identifiers = [row["id"] for row in records]
    _require(
        len(records) == len(set(identifiers)) == 50 and set(identifiers) == set(data),
        "Missing or duplicate frozen prediction IDs",
    )
    usage, requests = _ledger(path, summary, set(data), config, spec["skill_sha256"], evidence)
    content = skill.read_text(encoding="utf-8")
    scores = {}
    for row in records:
        item = data[row["id"]]
        _require(row["dataset"] == "searchqa" and row["split"] == "test", "Wrong prediction split")
        _require(
            row["condition"] == spec["condition"] and row["skill_id"] == spec["skill_sha256"],
            "Wrong prediction skill or condition",
        )
        _require(row["gold_answers"] == item["answers"], "Prediction reference answers differ")
        _require(row["question"] == item["question"], "Prediction question text differs")
        raw = row.get("raw_output", row.get("response", ""))
        calculated = evaluate(raw if row["status"] == "ok" else "", item["answers"], dataset="searchqa")
        if row["status"] != "ok":
            calculated.update(em=0.0, f1=0.0)
        for key in ("em", "f1"):
            _close(calculated[key], row[key], f"Recorded {key} differs")
        _require(calculated["answer"] == row["predicted_answer"], "Recorded extracted answer differs")
        expected_messages = build_prompts(example_from_record(item), content)
        actual_messages = [
            {"role": "system", "content": row["target_system_prompt"]},
            {"role": "user", "content": row["target_user_prompt"]},
        ]
        _require(actual_messages == expected_messages, "Archived prompt differs from frozen input")
        if row["status"] != "error":
            _require(requests.get(row["id"]) == expected_messages, "Metered request prompt differs")
        scores[row["id"]] = {"em": row["em"], "f1": row["f1"]}
    for metric in ("em", "f1"):
        _close(mean(row[metric] for row in records), summary[metric], f"Mean {metric} differs")
    truncated = sum(bool(row.get("output_truncated")) for row in records)
    _require(truncated == summary["truncated_predictions"], "Truncation count differs")
    _require(
        sum(row["status"] == "error" for row in records) == summary["failed_predictions"],
        "Failed prediction count differs",
    )
    gpus = _rows(path / "gpu.jsonl", evidence)
    names = sorted({row["name"] for row in gpus if row.get("name")})
    _require(bool(names), "Missing GPU identity")
    return (
        scores,
        {
            "seed": spec["seed"],
            "condition": spec["condition"],
            "origin": spec["origin"],
            "path": str(path),
            "skill_sha256": spec["skill_sha256"],
            "em": summary["em"],
            "f1": summary["f1"],
            "gpu_names": names,
            "truncated_predictions": truncated,
            "call_limit": config["budget"]["max_calls"],
            "output_token_limit": config["budget"]["max_completion_tokens"],
            **usage,
        },
        config["model"],
        environment,
    )


def _write_csv(path, rows):
    # 接收目标 CSV 路径及记录列表，用首行字段确定表头，写入后不返回数据。
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _validate_reuse_receipt(receipt):
    # 接收历史运行复用收据，核查可比性和授权。严格匹配时返回 False，有已披露硬件缺项时返回 True。
    """Unknown historical GPU details need explicit authorization, never false matches."""
    _require(receipt.get("reuse_allowed") is True, "Reuse was not authorized")
    checks = receipt.get("checks", {})
    _require(
        bool(checks) and all(value is True for value in checks.values()),
        "A model, software, request or data comparability check did not pass",
    )
    if receipt.get("strict_match_proven") is True:
        return False
    _require(
        receipt.get("status") == "passed_with_limitations",
        "Incomplete historical hardware proof must be disclosed",
    )
    _require(
        receipt.get("user_authorized_reuse_despite_missing_historical_gpu_metadata") is True,
        "Reuse with missing historical GPU metadata needs explicit user authorization",
    )
    _require(
        bool(receipt.get("missing_historical_hardware")),
        "Missing historical hardware fields must be enumerated",
    )
    return True


def audit_same_environment(batch: Path) -> Path:
    # 接收一次完成的冻结批次目录，校验原件与账本，按题配对、汇总成本并写入新目录。
    # 返回审计目录路径，证据不匹配或目标已存在时抛出异常。
    """Write a new small audit report without overwriting any completed evidence."""
    batch = Path(batch).resolve()
    destination = PROJECT_ROOT / "outputs/exploration/summary/same-environment" / batch.name
    _require(not destination.exists(), f"Refusing to overwrite audit: {destination}")
    evidence = {}
    plan = _read(batch / "plan.json", evidence)
    summary = _read(batch / "summary.json", evidence)
    _require(summary["status"] in {"completed", "completed_with_errors"}, "Batch is not completed")
    _require(plan["mode"] in {"reuse_combined_100", "rerun_both_200"}, "Unrecognized frozen execution mode")
    _require(
        plan["scorer_sha256"] == _hash(PROJECT_ROOT / "src/repro/evaluation/metrics.py"),
        "Frozen scoring version differs",
    )
    for relative, expected in plan["files_sha256"].items():
        path = (batch / relative).resolve()
        _require(path.is_relative_to(batch), "Frozen path escapes batch")
        _require(_hash(path) == expected, f"Frozen input changed: {relative}")
        evidence[str(path)] = expected
    for filename, expected in plan["source_files_sha256"].items():
        _require(_hash(filename) == expected, f"Source receipt changed: {filename}")
        evidence[str(Path(filename).resolve())] = expected
    manifest = _read(batch / "frozen/data/split_manifest.json", evidence)
    records = _rows(batch / "frozen/data/test.jsonl", evidence)
    data = {row["id"]: row for row in records}
    identifiers = plan["test_ids"]
    _require(len(data) == len(records) == 50 and list(data) == identifiers, "Frozen test order differs")
    _require(manifest["splits"]["test"]["ids"] == identifiers, "Manifest test IDs differ")
    _require(
        _hash(batch / "frozen/data/test.jsonl") == manifest["splits"]["test"]["sha256"],
        "Frozen test data checksum differs",
    )
    # 冻结规格列出四组比较对象，批次摘要只记录新跑的部分，两者按种子和条件对齐。
    specs = plan["compared_runs"]
    _require(
        len(specs) == 4 and len({(row["seed"], row["condition"]) for row in specs}) == 4,
        "Four distinct comparison specifications required",
    )
    new_runs = {(row["seed"], row["condition"]): row for row in summary["runs"]}
    _require(len(new_runs) == len(summary["runs"]), "Duplicate new run specification")
    expected_new_keys = {(row["seed"], row["condition"]) for row in specs if row["origin"] == "new"}
    _require(set(new_runs) == expected_new_keys, "Unexpected or missing new run")
    receipt = plan.get("reuse_receipt", {})
    historical_hardware_limited = False
    if any(row["origin"] == "reused" for row in specs):
        historical_hardware_limited = _validate_reuse_receipt(receipt)
    scores, audits, models, environments = {}, [], [], []
    for spec in specs:
        _require(spec["origin"] in {"new", "reused"}, "Unknown evidence origin")
        if spec["origin"] == "new":
            record = new_runs[spec["seed"], spec["condition"]]
            path = Path(record["path"]).resolve()
            _require(path.is_relative_to(batch / "runs"), "New run escapes its batch")
            _require(
                _read(path / "run_summary.json", evidence) == record["summary"],
                "Batch and new individual summary differ",
            )
        else:
            path = Path(spec["path"]).resolve()
        result, audit, model, environment = _run(path, spec, plan, data, manifest, evidence)
        scores[spec["seed"], spec["condition"]] = result
        audits.append(audit)
        models.append(
            {
                key: value
                for key, value in model.items()
                if key not in {"local_path", "base_url", "api_key_env"}
            }
        )
        environments.append({key: environment[key] for key in ("python", "packages")})
    _require(all(model == models[0] for model in models), "Generation settings differ among compared runs")
    _require(all(env == environments[0] for env in environments), "Recorded software versions differ")
    _require(all(row["gpu_names"] == audits[0]["gpu_names"] for row in audits), "Compared GPU models differ")
    main, paired, interval = paired_summary(scores, identifiers)
    expected_new = 100 if plan["mode"] == "reuse_combined_100" else 200
    new_base_predictions = 50 * sum(row["origin"] == "new" for row in audits)
    _require(new_base_predictions == expected_new, "New base-call count differs from frozen mode")
    _require(
        all(
            (row["call_limit"], row["output_token_limit"])
            == (audits[0]["call_limit"], audits[0]["output_token_limit"])
            for row in audits
        ),
        "Compared call or output-token limits differ",
    )
    _require(summary.get("temporary_server_stopped") is True, "Owned server cleanup unverified")
    server_command = _read(batch / "server_command.json", evidence)
    _require("repro.serving.app" in server_command["argv"], "Unexpected model-serving command")
    server_text = ""
    for name in ("stdout.log", "stderr.log"):
        log = (batch / "server" / name).resolve()
        evidence[str(log)] = _hash(log)
        server_text += log.read_text(encoding="utf-8")
    # 服务器记录独立复核新请求数，网络失败可以没有对应的服务端记录。
    server_posts = len(re.findall(r'"POST /v1/chat/completions HTTP/[^" ]+"', server_text))
    new_calls = sum(row["calls"] for row in audits if row["origin"] == "new")
    new_failed = sum(row["failed_calls"] for row in audits if row["origin"] == "new")
    _require(
        new_calls - new_failed <= server_posts <= new_calls,
        "Server POST count is inconsistent with metered requests",
    )
    for filename, checksum in evidence.items():
        _require(_hash(filename) == checksum, f"Source changed during audit: {filename}")
    destination.mkdir(parents=True)
    _write_csv(destination / "main-table.csv", main)
    _write_csv(destination / "paired-by-question.csv", paired)
    _write_csv(
        destination / "run-accounting.csv",
        [{**row, "gpu_names": ";".join(row["gpu_names"])} for row in audits],
    )
    result = {
        "status": "passed",
        "purpose": (
            "fixed 50-question A30 recheck with incomplete historical GPU metadata"
            if historical_hardware_limited
            else "fixed 50-question same-environment recheck"
        ),
        "strict_match_proven": not historical_hardware_limited,
        "batch": str(batch),
        "mode": plan["mode"],
        "primary_metric": "EM",
        "optimization_allowed": False,
        "test_feedback_to_method_development_allowed": False,
        "new_base_predictions": new_base_predictions,
        "new_metered_calls": sum(row["calls"] for row in audits if row["origin"] == "new"),
        "reused_metered_calls": sum(row["calls"] for row in audits if row["origin"] == "reused"),
        "server_post_requests": server_posts,
        "server_command": server_command,
        "temporary_server_stopped": True,
        "unknown_usage_calls": sum(row["unknown_usage_calls"] for row in audits),
        "retry_calls": sum(row["retry_calls"] for row in audits),
        "interval": interval,
        "scorer_sha256": plan["scorer_sha256"],
        "sources_sha256": evidence,
        "reuse_receipt": receipt,
        "historical_200_scope": (
            "coverage-only versus original, 72 to 74 EM, paired p=.216; not combined evidence"
        ),
        "model_requests_during_audit": 0,
    }
    (destination / "audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        (
            "# 固定 50 题 A30 环境复核（部分 GPU 历史配置缺证）"
            if historical_hardware_limited
            else "# 固定 50 题上的同环境复核"
        ),
        "",
        "比较对象为预先冻结的 seeds 1、2 的 original 与 combined（代码名 improved）技能。",
        "没有重新选择技能或超参数；两种子重复使用同一组 50 道题。这是既有报告固定子集上的复核，"
        "不能称作新增独立泛化测试。",
        "",
        "| seed | original EM | combined EM | original F1 | combined F1 | ΔEM pp | 得题 | 失题 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in main:
        lines.append(
            f"| {row['seed']} | {row['original_em_percent']:.2f} | {row['combined_em_percent']:.2f} | "
            f"{row['original_f1_percent']:.2f} | {row['combined_f1_percent']:.2f} | "
            f"{row['delta_em_pp']:.2f} | {row['only_combined_correct']:g} | "
            f"{row['only_original_correct']:g} |"
        )
    lines.extend(
        [
            "",
            "EM/F1 为百分数，差值为百分点。mean 行的得失题数为每种子均值，原始逐种子四格见主表。",
            "每种子的两组都对、仅 combined 对、仅 original 对、两组都错之和为 50；"
            "ΔEM = 100 ×（仅 combined 对 − 仅 original 对）/50。",
            "",
            f"平均 ΔEM 的 95% 区间为 [{interval['ci95_low_pp']:.2f}, {interval['ci95_high_pp']:.2f}] pp。",
            "先对每道题求跨两个种子的平均 EM 差，再按唯一 question ID 有放回重采样 5,000 次"
            "（随机种子 4051），取 2.5%/97.5% 分位数。区间条件于这两个已观察种子，"
            "反映这批题目的抽样不确定性；两个种子对运行波动的刻画仍有限。"
            "未作多重比较或反复验证选优校正。",
            "",
            f"执行模式：{plan['mode']}；新增基础预测 {new_base_predictions}，"
            f"新增计量调用 {result['new_metered_calls']}，复用调用 {result['reused_metered_calls']}。"
            "重试、失败、截断和未知 usage 逐运行保存在 run-accounting.csv，未知不填零。",
            "",
            "此前独立 200 题仅检验 coverage-only 对 original（72%→74%，配对 p=.216），"
            "不能作为 combined 泛化证据。本次没有选取或运行额外新 ID。",
            "",
            "原始预测、提示、参考答案与账本保留在原 run；本报告仅导出 seed/ID 对齐后的分数，"
            "没有复制题目/答案，也不向优化器提供测试反馈。来源 SHA-256 在审计前后保持一致。",
        ]
    )
    if historical_hardware_limited:
        lines[2:2] = [
            "旧 A30 的部分 GPU 配置元数据缺失，不能声称已逐项证明配置完全一致。",
            "用户在知悉缺证后授权复用旧分数；所有可核对的模型、软件、请求和数据项均须匹配，任何硬不匹配都不可跳过。",
            "Missing historical GPU fields: " + ", ".join(receipt["missing_historical_hardware"]),
            "",
        ]
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination
