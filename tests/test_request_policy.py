# 验证问答的截断计零与优化器的受限重试。用模拟响应核对原始内容、采样种子和请求账本。
"""Truncation and structural retries are explicit, metered and reproducible."""

import json
from copy import deepcopy

import httpx
import pytest

from repro.artifacts import RunStore
from repro.config import DEFAULTS
from repro.contracts import QAExample
from repro.inference.accounting import UsageLedger
from repro.inference.client import ChatClient
from repro.inference.seeding import optimizer_retry_seed
from repro.integration.model_bridge import OperatorAttemptLimit, OptimizerBridge
from repro.integration.qa_adapter import execute_examples


def client(store, respond):
    # 接收运行存储和模拟响应函数，返回带预算账本及模拟 HTTP 传输的客户端。
    cfg = deepcopy(DEFAULTS["model"])
    cfg.update(temperature=0.6, top_p=1.0, top_k=50)
    return ChatClient(
        cfg,
        UsageLedger(
            max_calls=10, max_completion_tokens=10000, sink=lambda row: store.append_jsonl("calls.jsonl", row)
        ),
        transport=httpx.MockTransport(respond),
    )


def answer(reason, text="<answer>Paris</answer>"):
    # 接收模型返回的结束原因与答复文字，返回含用量字段的模型接口响应样例。
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}, "finish_reason": reason}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 8},
        },
    )


def test_network_retry_preserves_payload_seed_and_logical_attempt(tmp_path):
    # 模拟一次网络端失败与随后成功，检查重试保留同一请求参数与种子，并单独入账。
    seen = []

    def respond(request):
        # 接收请求并保存请求体，第一次返回服务端故障，后续返回成功答复。
        seen.append(json.loads(request.content))
        return httpx.Response(503) if len(seen) == 1 else answer("stop")

    store = RunStore(tmp_path)
    chat = client(store, respond)
    chat.generate([{"role": "user", "content": "question"}], seed=123, metadata={"operator_attempt": 7})
    chat.close()
    assert seen[0] == seen[1] and seen[0]["seed"] == 123
    assert (seen[0]["top_p"], seen[0]["top_k"]) == (1.0, 50)
    records = [json.loads(line) for line in (store.path / "calls.jsonl").read_text().splitlines()]
    starts = [r for r in records if r["event"] == "call_started"]
    assert [r["metadata"]["http_attempt"] for r in starts] == [1, 2]
    assert all(r["metadata"]["operator_attempt"] == 7 for r in starts)


def test_optimizer_rejects_truncation_and_advances_reproducible_seed(tmp_path):
    # 模拟优化器截断后重试，断言变更种子可复现且账本保留截断原件。
    sequences = []
    for repetition in range(2):
        seen = []

        def respond(request, seen=seen):
            # 接收请求和本轮记录，把本次种子收进列表，构造首次截断和后续成功的优化器响应。
            seen.append(json.loads(request.content)["seed"])
            return answer("length" if len(seen) == 1 else "stop", text='{"new_skill":"fixture"}')

        store = RunStore(tmp_path / str(repetition))
        chat = client(store, respond)
        bridge = OptimizerBridge(chat, store, seed_policy="optimizer_retry_v1")
        with bridge.phase("initialization", 2):
            text, _usage = bridge.chat_optimizer("system", "user", stage="init", max_completion_tokens=30)
        chat.close()
        assert text == '{"new_skill":"fixture"}'
        assert seen == [optimizer_retry_seed(42, "initialization", "init", n) for n in (1, 2)]
        assert seen[0] == 42
        assert len(set(seen)) == 2
        assert json.loads((store.path / "operators/call_00001.json").read_text())["output_truncated"]
        sequences.append(seen)
    assert sequences[0] == sequences[1]


def test_optimizer_truncation_cannot_bypass_attempt_bound(tmp_path):
    # 模拟每次优化请求都截断，检查达到尝试上限即结束，所有用量照常计入。
    store = RunStore(tmp_path)
    chat = client(store, lambda request: answer("length"))
    bridge = OptimizerBridge(chat, store, seed_policy="optimizer_retry_v1")
    with bridge.phase("init", 2), pytest.raises(OperatorAttemptLimit):
        bridge.chat_optimizer("system", "user", max_completion_tokens=30)
    assert chat.ledger.summary()["calls"] == 2
    assert chat.ledger.summary()["unknown_usage_calls"] == 0
    chat.close()


def test_truncated_qa_is_zero_even_if_partial_output_contains_correct_answer(tmp_path):
    # 给问答适配器一个含正确答案的截断回复，断言计分答案为空、EM/F1 为零并保留原文。
    store = RunStore(tmp_path)
    chat = client(store, lambda request: answer("length"))
    example = QAExample("example", "searchqa", "train", "Which city?", "Paris is a city.", ("Paris",))
    row = execute_examples([example], "", chat, store, "original")[0]
    chat.close()
    assert row["status"] == "truncated" and row["output_truncated"]
    assert row["em"] == row["f1"] == 0 and row["predicted_answer"] == ""
    assert row["raw_output"] == "<answer>Paris</answer>"
    assert row["failure_type"] == "output_truncated" and "truncated" in row["fail_reason"]


def test_each_optimizer_stage_starts_with_base_seed_then_retries_change_seed(tmp_path):
    # 给两个算子阶段发送请求，核对每个阶段首次使用基础种子，后续尝试派生新种子。
    seen = []

    def respond(request):
        # 接收算子请求，收集请求中的采样种子并返回成功答复。
        seen.append(json.loads(request.content)["seed"])
        return answer("stop")

    store = RunStore(tmp_path)
    chat = client(store, respond)
    bridge = OptimizerBridge(chat, store, seed_policy="optimizer_retry_v1")
    with bridge.phase("generation_1", 4):
        for stage in ("mutation_other", "mutation_graph", "mutation_graph"):
            bridge.chat_optimizer("system", "user", stage=stage, max_completion_tokens=30)
    chat.close()
    assert seen[:2] == [42, 42]
    assert seen[2] == optimizer_retry_seed(42, "generation_1", "mutation_graph", 2)
    assert seen[2] != 42
