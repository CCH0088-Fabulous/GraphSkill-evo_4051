# 测试历史结果复用的严格判定，分别覆盖硬件缺项、已知不匹配和全部已验证的情形。
"""Synthetic reuse-gate checks; no model or held-out evaluation."""

from repro.experiments.same_environment_plan import decide_reuse


def test_missing_historical_gpu_does_not_become_a_strict_match():
    # 给出硬件记录缺项，断言严格比较不会因此通过。
    receipt = decide_reuse({"model": True, "software": True}, ["MIG"])
    assert not receipt["reuse_allowed"]
    assert receipt["status"] == "not_proven"
    assert receipt["failed_checks"] == []


def test_known_environment_mismatch_remains_a_failure():
    # 给出明确的环境不一致，断言复用被拒绝并记下失败项。
    receipt = decide_reuse({"model": False, "software": True}, ["MIG"])
    assert not receipt["reuse_allowed"]
    assert receipt["failed_checks"] == ["model"]


def test_fully_verified_inputs_can_pass_the_strict_gate():
    # 给出全通过的检查和完整硬件记录，断言返回允许严格复用。
    receipt = decide_reuse({"model": True, "software": True}, [])
    assert receipt["reuse_allowed"]
    assert receipt["status"] == "passed"
