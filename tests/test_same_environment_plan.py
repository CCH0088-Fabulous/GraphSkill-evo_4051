"""Synthetic reuse-gate checks; no model or held-out evaluation."""

from repro.experiments.same_environment_plan import decide_reuse


def test_missing_historical_gpu_does_not_become_a_strict_match():
    receipt = decide_reuse({"model": True, "software": True}, ["MIG"])
    assert not receipt["reuse_allowed"]
    assert receipt["status"] == "not_proven"
    assert receipt["failed_checks"] == []


def test_known_environment_mismatch_remains_a_failure():
    receipt = decide_reuse({"model": False, "software": True}, ["MIG"])
    assert not receipt["reuse_allowed"]
    assert receipt["failed_checks"] == ["model"]


def test_fully_verified_inputs_can_pass_the_strict_gate():
    receipt = decide_reuse({"model": True, "software": True}, [])
    assert receipt["reuse_allowed"]
    assert receipt["status"] == "passed"
