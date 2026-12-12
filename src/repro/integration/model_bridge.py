"""Temporarily route upstream optimizers and counters through one local client."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

from repro.artifacts import RunStore
from repro.inference.seeding import optimizer_retry_seed, optimizer_seed
from repro.selectors import get_selector

_UPSTREAM_LOCK = threading.RLock()


class OperatorAttemptLimit(RuntimeError):
    """Invalid graph generations exhausted the explicitly bounded operation phase."""


class OptimizerBridge:
    def __init__(self, client: Any, store: RunStore, *, seed_policy: str = "fixed") -> None:
        self.client, self.store = client, store
        self.seed_policy = seed_policy
        self.calls = 0
        self._scope: str | None = None
        self._limit = 0
        self._attempts = 0
        self._stage_attempts: dict[str, int] = {}

    @contextlib.contextmanager
    def phase(self, name: str, max_attempts: int) -> Iterator[None]:
        # 保存外层状态，允许嵌套阶段；yield 把控制权交给 with 内的训练代码。
        previous = (self._scope, self._limit, self._attempts, self._stage_attempts)
        self._scope, self._limit, self._attempts = name, max_attempts, 0
        self._stage_attempts = {}
        try:
            yield
        finally:
            # 正常返回或异常退出均恢复外层计数，避免阶段状态泄漏到下一次调用。
            self._scope, self._limit, self._attempts, self._stage_attempts = previous

    def chat_optimizer(
        self,
        system: str,
        user: str,
        max_completion_tokens: int = 4096,
        retries: int = 3,
        stage: str = "optimizer",
        reasoning_effort=None,
        timeout=None,
    ) -> tuple[str, dict[str, Any]]:
        if self._scope is None:
            raise RuntimeError("Upstream optimizer invoked outside a bounded integration phase")
        # 此处限制优化器生成尝试；单次 generate 内的 HTTP 重试由计量客户端负责。
        while True:
            if self._attempts >= self._limit:
                raise OperatorAttemptLimit(f"Operator phase '{self._scope}' exhausted {self._limit} attempts")
            self._attempts += 1
            stage_attempt = self._stage_attempts.get(stage, 0) + 1
            self._stage_attempts[stage] = stage_attempt
            # 这是桥接调用编号；包含 HTTP 重试的真实请求数以 client.ledger 为准。
            self.calls += 1
            base_seed = getattr(self.client, "seed", 42)
            # 派生策略按阶段和尝试号使用稳定摘要；固定策略沿用基础种子。
            request_seed = (
                optimizer_seed(base_seed, self._scope, stage, self._attempts)
                if self.seed_policy == "optimizer_attempt_v1"
                else base_seed
            )
            if self.seed_policy == "optimizer_retry_v1":
                # 同一 stage 首次沿用基础种子，之后按该 stage 的尝试号改变采样。
                request_seed = optimizer_retry_seed(base_seed, self._scope, stage, stage_attempt)
            record: dict[str, Any] = {
                "stage": stage,
                "phase": self._scope,
                "attempt": self._attempts,
                "system": system,
                "user": user,
                "seed": request_seed,
                "seed_policy": self.seed_policy,
                "seed_attempt": stage_attempt,
                "upstream_retries_argument": retries,
                "retry_owner": "repro.inference.client",
            }
            try:
                # 初始化、修订及再次生成都经过同一客户端，预算和失败请求统一入账。
                result = self.client.generate(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    role="optimizer",
                    max_tokens=max_completion_tokens,
                    seed=request_seed,
                    metadata={
                        "stage": stage,
                        "phase": self._scope,
                        "operator_attempt": self._attempts,
                        "seed_attempt": stage_attempt,
                        "seed_policy": self.seed_policy,
                    },
                )
                # 任一用量缺失时总量保持 None，不能把未知消耗记作零。
                usage = {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": (
                        result.prompt_tokens + result.completion_tokens
                        if result.prompt_tokens is not None and result.completion_tokens is not None
                        else None
                    ),
                }
                truncated = result.finish_reason == "length"
                record.update(
                    raw_response=result.content,
                    usage=usage,
                    finish_reason=result.finish_reason,
                    output_truncated=truncated,
                )
                if truncated:
                    # 截断仍消耗一次尝试与请求预算；拒绝不完整输出后，在上限内重新生成。
                    self.store.record_event(
                        "optimizer_output_truncated",
                        stage=stage,
                        phase=self._scope,
                        operator_attempt=self._attempts,
                        seed=request_seed,
                    )
                    continue
                return result.content, usage
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                # continue、return 和异常都会经过这里，原始响应或错误证据不会被跳过。
                self.store.save_json(f"operators/call_{self.calls:05d}.json", record)

    def token_summary(self) -> dict[str, Any]:
        # 汇总共用账本，并保留用量完整性标记，不能把已知小计当作完整消耗。
        summary = self.client.ledger.summary()
        by_role = {
            role: {
                "calls": counts["calls"],
                "prompt_tokens": counts["prompt_tokens"],
                "completion_tokens": counts["completion_tokens"],
                "total_tokens": counts["prompt_tokens"] + counts["completion_tokens"],
            }
            for role, counts in summary.get("by_role", {}).items()
        }
        return {
            **by_role,
            "_total": {
                "calls": summary["calls"],
                "prompt_tokens": summary["prompt_tokens"],
                "completion_tokens": summary["completion_tokens"],
                "total_tokens": summary["prompt_tokens"] + summary["completion_tokens"],
                "usage_complete": summary["usage_complete"],
                "unknown_usage_calls": summary["unknown_usage_calls"],
            },
        }


@contextlib.contextmanager
def scoped_upstream(bridge: OptimizerBridge, *, selector_name: str, dataset: str) -> Iterator[None]:
    """Restore every upstream global after success or failure; serialize patches."""
    import graphskillevo.evaluation as evaluation
    import graphskillevo.model as model
    import graphskillevo.trainer as trainer

    # 按注册名解析失败选择策略；未知策略直接失败，不静默退回 original。
    selector = get_selector(selector_name)
    original_task_context = trainer.build_initial_task_context

    def sample_failures(rows, *, failure_k, seed):
        # 验证样本可用于选技能，但不能成为反馈给优化器的训练失败案例。
        if failure_k > 0 and any(row.get("split") != "train" for row in rows):
            raise ValueError("Only training failures may be selected for optimizer feedback")
        selected = selector.select(rows, k=failure_k, seed=seed)
        if failure_k > 0:
            bridge.store.record_event(
                "training_failure_batch",
                selector=selector_name,
                seed=seed,
                source_ids=[row["id"] for row in rows],
                selected_ids=[row["id"] for row in selected],
            )
        return selected

    def task_context(cfg):
        if dataset == "hotpotqa":
            return (
                "HotpotQA: answer a question from supplied titled passages, connecting evidence across "
                "passages or comparing entities when needed. Return a short answer in <answer> tags. "
                "Reference answers and supporting-fact annotations are not task inputs."
            )
        return original_task_context(cfg)

    # 上游入口是模块全局变量；可重入锁串行化补丁范围，ExitStack 退出时逆序恢复。
    with _UPSTREAM_LOCK, contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(model, "chat_optimizer", bridge.chat_optimizer))
        stack.enter_context(patch.object(trainer, "configure_models", lambda cfg: None))
        stack.enter_context(patch.object(trainer, "_get_token_summary", bridge.token_summary))
        stack.enter_context(patch.object(trainer, "_reset_token_tracker", lambda: None))
        stack.enter_context(patch.object(trainer, "build_initial_task_context", task_context))
        stack.enter_context(patch.object(evaluation, "_sample_failure_rows", sample_failures))
        # yield 期间训练器看到本地入口；即使训练抛错，with 也会撤销全部已注册补丁。
        yield
