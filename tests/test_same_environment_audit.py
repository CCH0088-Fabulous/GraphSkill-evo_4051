"""Synthetic paired-statistic boundary tests, never model or research results."""

import pytest

from repro.evaluation.same_environment import _ledger, paired_summary


def _scores(seed, condition):
    return {f"q{i}": {"em": int(i < (30 if condition == "original" else 31)), "f1": 0.7} for i in range(50)}


def test_exact_four_cells_and_question_cluster_interval():
    ids = [f"q{i}" for i in range(50)]
    runs = {
        (seed, condition): _scores(seed, condition)
        for seed in (1, 2)
        for condition in ("original", "improved")
    }
    main, pairs, interval = paired_summary(runs, ids, resamples=100)
    assert len(pairs) == 100
    for row in main:
        assert row["delta_em_pp"] == 2
        assert row["both_correct"] == 30
        assert row["only_combined_correct"] == 1
        assert row["only_original_correct"] == 0
        assert row["both_wrong"] == 19
    assert interval["n_unique_questions"] == 50
    assert interval["delta_em_pp"] == 2
    assert interval["ci95_low_pp"] == 0
    assert interval["ci95_high_pp"] >= 2
    assert main[-1]["n_prediction_records_per_condition"] == 100
    assert paired_summary(runs, ids, resamples=100) == (main, pairs, interval)


def test_same_question_seeds_are_not_independent_bootstrap_units():
    ids = [f"q{i}" for i in range(50)]
    runs = {
        (seed, condition): {identifier: {"em": 0, "f1": 0} for identifier in ids}
        for seed in (1, 2)
        for condition in ("original", "improved")
    }
    runs[1, "improved"]["q0"]["em"] = 1
    runs[2, "original"]["q0"]["em"] = 1
    _, _, interval = paired_summary(runs, ids, resamples=100)
    assert interval["delta_em_pp"] == interval["ci95_low_pp"] == interval["ci95_high_pp"] == 0


@pytest.mark.parametrize("corruption", ["missing_seed", "foreign_id", "duplicate_ids", "nonbinary"])
def test_bad_pairing_fails(corruption):
    ids = [f"q{i}" for i in range(50)]
    runs = {
        (seed, condition): _scores(seed, condition)
        for seed in (1, 2)
        for condition in ("original", "improved")
    }
    if corruption == "missing_seed":
        del runs[2, "improved"]
    elif corruption == "foreign_id":
        runs[2, "improved"]["foreign"] = runs[2, "improved"].pop("q0")
    elif corruption == "duplicate_ids":
        ids[-1] = ids[0]
    else:
        runs[2, "improved"]["q0"]["em"] = 0.5
    with pytest.raises(ValueError):
        paired_summary(runs, ids, resamples=100)


def test_ledger_unknown_usage_is_recorded_not_zeroed(monkeypatch, tmp_path):
    started = {
        "event": "call_started",
        "call_id": "call",
        "role": "target",
        "metadata": {
            "sample_id": "q",
            "split": "test",
            "dataset": "searchqa",
            "skill_id": "skill",
            "http_attempt": 1,
        },
    }
    request = {
        "model": "model",
        "temperature": 0.6,
        "seed": 1,
        "top_p": 1.0,
        "top_k": 50,
        "max_completion_tokens": 20,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [],
    }
    finished = {
        **started,
        "event": "call_finished",
        "status": "error",
        "request": request,
        "prompt_tokens": None,
        "completion_tokens": None,
        "charged_completion_tokens": 20,
    }
    monkeypatch.setattr("repro.evaluation.same_environment._rows", lambda *args: [started, finished])
    usage = {
        "calls": 1,
        "completed_calls": 1,
        "pending_calls": 0,
        "failed_calls": 1,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "charged_completion_tokens": 20,
        "unknown_usage_calls": 1,
        "usage_complete": False,
    }
    config = {
        "model": {
            "name": "model",
            "temperature": 0.6,
            "top_p": 1.0,
            "top_k": 50,
            "max_completion_tokens": 20,
            "enable_thinking": False,
        },
        "experiment": {"seed": 1},
    }
    result, _ = _ledger(tmp_path, {"usage": usage}, {"q"}, config, "skill", {})
    assert result["unknown_usage_calls"] == 1
    assert not result["usage_complete"]
    assert result["charged_completion_tokens"] == 20


def test_explicit_reuse_authorization_cannot_override_hard_mismatch():
    from repro.evaluation.same_environment import _validate_reuse_receipt

    receipt = {
        "reuse_allowed": True,
        "status": "passed_with_limitations",
        "strict_match_proven": False,
        "user_authorized_reuse_despite_missing_historical_gpu_metadata": True,
        "missing_historical_hardware": ["MIG mode", "GPU UUID"],
        "checks": {"model": True, "software": True, "requests": True, "test_ids": True},
    }
    assert _validate_reuse_receipt(receipt) is True
    receipt["user_authorized_reuse_despite_missing_historical_gpu_metadata"] = False
    with pytest.raises(ValueError, match="explicit user authorization"):
        _validate_reuse_receipt(receipt)
    receipt["user_authorized_reuse_despite_missing_historical_gpu_metadata"] = True
    receipt["checks"]["model"] = False
    with pytest.raises(ValueError, match="did not pass"):
        _validate_reuse_receipt(receipt)
    receipt["checks"]["model"] = True
    receipt["strict_match_proven"] = True
    receipt["status"] = "passed"
    assert _validate_reuse_receipt(receipt) is False
