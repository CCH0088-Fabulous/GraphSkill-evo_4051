# 测试固定 50 题计划的执行与预检。用替身服务覆盖复用、冻结输入变化、失败状态和请求预算。
"""Synthetic fixtures verify orchestration boundaries, never research inference."""

import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pytest

from repro.artifacts.fingerprints import file_sha256
from repro.config import load_config
from repro.contracts import QAExample
from repro.datasets.manifests import freeze_splits
from repro.experiments import same_environment as runner


def _json(path, value):
    # 接收路径和夹具数据，确保父目录存在并写出 JSON 文件。
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(tmp_path, monkeypatch, reuse=True):
    # 接收临时目录、替换工具和复用标志，构造完整冻结夹具，返回计划路径、计划和模型身份。
    batch = tmp_path / "batch"
    batch.mkdir()
    data = batch / "frozen/data"
    sizes = {"train": 100, "val": 30, "test": 50}
    examples = {split: [QAExample(f"{split}-{i}", "searchqa", split, "fixture", "fixture", ("answer",))
                        for i in range(count)] for split, count in sizes.items()}
    manifest = freeze_splits("searchqa", examples, data, sizes, course_limits=False)
    identity = {"fingerprint_sha256": "fixture-model", "precision": "bfloat16",
                "attention_implementation": "sdpa", "device": "cuda:0"}
    monkeypatch.setattr(runner, "capture_model_identity", lambda *args, **kwargs: deepcopy(identity))
    monkeypatch.setattr(runner, "environment_snapshot", lambda **kwargs: {"synthetic_fixture": True})
    hardware = {"query": "fixture-static-query", "stdout": "fixture-GPU",
                "environment": {"CUDA_VISIBLE_DEVICES": None, "CUDA_DEVICE_ORDER": None}}
    monkeypatch.setattr(runner, "capture_hardware", lambda query: deepcopy(hardware))
    monkeypatch.setattr(runner, "source_snapshot", lambda: {"synthetic_fixture": True})
    config = load_config("config.yaml", presets=["course", "searchqa.course", "exploration"])
    config["data"].update(split_dir=str(data), manifest=str(data / "split_manifest.json"))
    jobs, reused, frozen = [], [], {}
    for path in data.iterdir():
        frozen[path.relative_to(batch).as_posix()] = file_sha256(path)
    for seed in (1, 2):
        for condition in ("original", "improved"):
            skill = batch / f"frozen/skills/seed-{seed}-{condition}.md"
            skill.parent.mkdir(parents=True, exist_ok=True)
            skill.write_text(f"synthetic fixture {seed} {condition}\n", encoding="utf-8")
            checksum = file_sha256(skill)
            frozen[skill.relative_to(batch).as_posix()] = checksum
            if reuse and condition == "improved":
                old = batch / f"reused/seed-{seed}"
                _json(old / "run_summary.json", {"status": "completed"})
                (old / "skills").mkdir()
                (old / "skills/evaluated.md").write_bytes(skill.read_bytes())
                reused.append({"seed": seed, "condition": condition, "path": str(old),
                               "skill_sha256": checksum})
                continue
            cfg = deepcopy(config)
            name = f"seed-{seed}-{condition}"
            cfg["experiment"].update(seed=seed, condition=condition, allow_test=True,
                                     output_root=str(batch / "runs" / name))
            cfg["evolution"]["selector"] = condition
            jobs.append({"name": name, "seed": seed, "condition": condition, "skill": str(skill),
                         "skill_sha256": checksum, "config": cfg})
    source = tmp_path / "unchanged-source.py"
    source.write_bytes(b"# synthetic source fingerprint\n")
    plan = {"jobs": jobs, "reused_runs": reused, "files_sha256": frozen,
            "source_files_sha256": {str(source): file_sha256(source)}, "model_identity": identity,
            "test_ids": manifest["splits"]["test"]["ids"],
            "reuse_receipt": {"status": "passed" if reuse else "not_reusable", "reuse_allowed": reuse},
            "hardware_snapshot": hardware, "software_snapshot": {"synthetic_fixture": True},
            "software_packages": {}}
    plan_path = batch / "plan.json"
    _json(plan_path, plan)
    return plan_path, plan, identity


def _stub_execution(monkeypatch, plan, identity, *, fail=False, calls=50):
    # 接收计划、模型身份和可选故障设置，挂接服务与基线替身，返回生命周期及评估调用列表。
    lifecycle, evaluations = [], []

    @contextmanager
    def server(*args):
        # 模拟服务生命周期，产出启动命令样例，退出时记录服务停止。
        lifecycle.append("start")
        try:
            yield ["fixture-server"]
        finally:
            lifecycle.append("stop")

    def baseline(config, *, split, saved_skill):
        # 接收评估配置、分区和冻结技能，记录本次调用，模拟正常时返回保存的运行目录。
        evaluations.append((deepcopy(config), split, saved_skill.read_bytes()))
        if fail:
            raise RuntimeError("bounded fixture failure")
        path = Path(config["experiment"]["output_root"]) / "fixture-run"
        sha = file_sha256(saved_skill)
        summary = {"status": "completed", "dataset": "searchqa", "split": "test", "n": 50,
                   "condition": config["experiment"]["condition"], "usage": {"calls": calls}}
        _json(path / "run_summary.json", summary)
        _json(path / "model_identity.json", identity)
        _json(path / "data_manifest.json", {"splits": {"test": {"ids": plan["test_ids"]}}})
        (path / "skills").mkdir()
        (path / "skills/evaluated.md").write_bytes(saved_skill.read_bytes())
        rows = [{"id": identifier, "condition": config["experiment"]["condition"],
                 "split": "test", "skill_id": sha} for identifier in plan["test_ids"]]
        (path / "predictions.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        return path

    monkeypatch.setattr(runner, "managed_transformers_server", server)
    monkeypatch.setattr(runner, "run_baseline", baseline)
    return lifecycle, evaluations


def test_preflight_locks_two_jobs_and_never_starts_service(tmp_path, monkeypatch):
    # 在复用计划上执行预检，核对只有两个新任务，并断言预检不启动模型服务。
    path, plan, _ = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, "managed_transformers_server",
                        lambda *args: pytest.fail("Preflight must not start a server"))
    actual = runner.validate_plan(path)
    assert len(actual["jobs"]) == 2
    assert all(job["condition"] == "original" for job in actual["jobs"])
    assert actual["test_ids"] == plan["test_ids"]
    assert not (path.parent / "summary.json").exists()


@pytest.mark.parametrize(
    "changed", ["skill", "source", "model", "reuse", "retries", "duplicate", "hardware", "software"]
)
def test_preflight_rejects_changed_frozen_inputs(tmp_path, monkeypatch, changed):
    # 按参数修改计划或冻结原件，断言发生不一致时预检拒绝执行。
    path, plan, identity = _fixture(tmp_path, monkeypatch)
    if changed == "skill":
        Path(plan["jobs"][0]["skill"]).write_bytes(b"changed")
    elif changed == "source":
        Path(next(iter(plan["source_files_sha256"]))).write_bytes(b"changed")
    elif changed == "model":
        identity["fingerprint_sha256"] = "different"
    elif changed == "reuse":
        plan["reuse_receipt"]["reuse_allowed"] = False
        _json(path, plan)
    elif changed == "retries":
        plan["jobs"][0]["config"]["model"]["max_retries"] = 2
        _json(path, plan)
    elif changed == "hardware":
        monkeypatch.setattr(runner, "capture_hardware", lambda query: {"different": "GPU"})
    elif changed == "software":
        monkeypatch.setattr(runner, "environment_snapshot", lambda **kwargs: {"different": "software"})
    else:
        plan["jobs"].append(deepcopy(plan["jobs"][0]))
        _json(path, plan)
    with pytest.raises(ValueError):
        runner.validate_plan(path)


@pytest.mark.parametrize("reuse,count", [(True, 2), (False, 4)])
def test_one_owned_service_runs_only_registered_jobs(tmp_path, monkeypatch, reuse, count):
    # 按配置分别构造复用或完整重跑计划，核对执行次数、任务范围和唯一服务的生命周期。
    path, plan, identity = _fixture(tmp_path, monkeypatch, reuse)
    lifecycle, evaluations = _stub_execution(monkeypatch, plan, identity)
    batch = runner.execute_plan(path)
    result = json.loads((batch / "summary.json").read_text())
    assert result["status"] == "completed"
    assert lifecycle == ["start", "stop"]
    assert len(evaluations) == len(result["runs"]) == count
    assert result["new_base_qa_calls"] == result["new_actual_metered_calls"] == 50 * count
    assert result["maximum_new_requests_including_http_retries"] == 100 * count
    assert all(split == "test" for _, split, _ in evaluations)
    assert result["optimization_allowed"] is False
    assert result["test_feedback_to_method_development_allowed"] is False


def test_failure_stops_without_auto_rerun_and_unknown_calls_stay_unknown(tmp_path, monkeypatch):
    # 让替身子运行失败并核对批次停止，检查未知请求数不会被填成零。
    path, plan, identity = _fixture(tmp_path, monkeypatch)
    lifecycle, evaluations = _stub_execution(monkeypatch, plan, identity, fail=True)
    result_path = runner.execute_plan(path)
    result = json.loads((result_path / "summary.json").read_text())
    assert result["status"] == "incomplete"
    assert lifecycle == ["start", "stop"]
    assert len(evaluations) == 1
    assert result["new_actual_metered_calls"] is None
    assert result["runs_with_unavailable_call_count"] == 1
    before = (result_path / "summary.json").read_bytes()
    with pytest.raises(ValueError, match="restart"):
        runner.execute_plan(path)
    assert (result_path / "summary.json").read_bytes() == before


def test_explicit_retry_bound_violation_is_preserved_as_failure(tmp_path, monkeypatch):
    # 构造超出每题重试上限的账本，断言该运行的违规结果以失败状态记录。
    path, plan, identity = _fixture(tmp_path, monkeypatch)
    lifecycle, evaluations = _stub_execution(monkeypatch, plan, identity, calls=101)
    batch = runner.execute_plan(path)
    result = json.loads((batch / "summary.json").read_text())
    assert result["status"] == "incomplete"
    assert "retry bound" in result["error"]
    assert len(evaluations) == 1
    assert lifecycle == ["start", "stop"]
    assert result["new_actual_metered_calls"] == 101


@pytest.mark.parametrize("override,allowed", [
    ({}, True),
    ({"user_authorized_reuse_despite_missing_historical_gpu_metadata": False}, False),
    ({"user_authorized_reuse_despite_missing_historical_gpu_metadata": "true"}, False),
    ({"strict_match_proven": True}, False),
    ({"missing_historical_hardware": []}, False),
    ({"status": "not_proven"}, False),
    ({"checks": {"model_identity": False}}, False),
    ({"checks": {"model_identity": None}}, False),
])
def test_limited_reuse_requires_explicit_user_authorization_and_no_hard_mismatch(
    tmp_path, monkeypatch, override, allowed
):
    # 按参数改变授权和匹配状态，核对历史 GPU 缺项可接受的具体条件。
    path, plan, identity = _fixture(tmp_path, monkeypatch)
    receipt = {
        "reuse_allowed": True, "status": "passed_with_limitations", "strict_match_proven": False,
        "user_authorized_reuse_despite_missing_historical_gpu_metadata": True,
        "missing_historical_hardware": ["historical device UUID and MIG/CUDA visibility not recorded"],
        "checks": {"model_identity": True, "decoder": True, "scorer": True, "software": True},
    }
    receipt.update(override)
    plan["reuse_receipt"] = receipt
    _json(path, plan)
    if not allowed:
        with pytest.raises(ValueError):
            runner.validate_plan(path)
        return
    runner.validate_plan(path)
    _, evaluations = _stub_execution(monkeypatch, plan, identity)
    batch = runner.execute_plan(path)
    summary = json.loads((batch / "summary.json").read_text())
    assert len(evaluations) == 2
    assert summary["new_base_qa_calls"] == 100
    assert summary["reuse_status"] == "passed_with_limitations"
    assert summary["strict_match_proven"] is False
    assert summary["missing_historical_hardware"]
    assert summary["user_authorized_reuse_despite_missing_historical_gpu_metadata"] is True
