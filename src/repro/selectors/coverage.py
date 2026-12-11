"""Choose complementary observations from one scored training rollout."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from repro.selectors.original import OriginalFailureSelector


def feedback_signal(row: dict[str, Any]) -> str:
    """Observable scoring outcomes, never inferred causes of an error."""
    # 这里只标记请求状态、空答案和词重叠等可观察现象，不能据此认定错误原因。
    if row["status"] != "ok":
        return row["status"]
    if not row["predicted_answer"].strip():
        return "empty_answer"
    return "partial_overlap" if row["f1"] > 0 else "no_overlap"


@dataclass(frozen=True)
class CoverageSelector:
    diversify_questions: bool
    cover_types: bool = True

    def select(self, rows: Sequence[dict[str, Any]], *, k: int, seed: int) -> list[dict[str, Any]]:
        # rows 是同一次训练评估的逐题记录；反馈候选沿用原策略的失败判定。
        if k <= 0:
            return []
        if any(row["split"] != "train" for row in rows):
            raise ValueError("Failure feedback must come from training")
        original = OriginalFailureSelector()
        baseline = original.select(rows, k=k, seed=seed)
        failures = original.select(rows, k=len(rows), seed=seed)
        if len(failures) <= k:
            return baseline
        # baseline 的随机顺序排在前面，其余失败随后；评分完全相同时沿用此顺序。
        priority = [row["id"] for row in baseline]
        by_id = {row["id"]: row for row in failures}
        if len(by_id) != len(failures):
            raise ValueError("Duplicate training failure ID")
        # 展开基线 ID 和完整失败池 ID；dict.fromkeys 去重并保留各 ID 首次出现的顺序。
        pending = list(dict.fromkeys([*priority, *by_id]))
        signals = {key: feedback_signal(row) for key, row in by_id.items()}
        # casefold 统一大小写，再转为去重词集合；词汇相似度只读题面，不使用参考答案。
        tokens = {key: set(re.findall(r"\w+", row["question"].casefold())) for key, row in by_id.items()}
        covered: set[str] = set()
        # 开启题面多样性时，similarity[id] 保存该候选与所有已选题的最大 Jaccard 相似度。
        similarity = dict.fromkeys(pending, 0.0)
        chosen = []
        for _ in range(k):
            # 元组按字典序比较：cover_types 开启时先补未覆盖类型，再降低相似度。
            # max 遇到并列返回 pending 中最早的项，因此第一题保留 baseline 的首选。
            key = max(pending, key=lambda i: (self.cover_types and signals[i] not in covered, -similarity[i]))
            pending.remove(key)
            chosen.append(by_id[key])
            covered.add(signals[key])
            # 关闭题面多样性时 similarity 始终为 0，只按类型与既定顺序选择。
            if self.diversify_questions:
                # 每次只加入与新选题的比较，再累积最大值，避免与任一已选题过于相似。
                for other in pending:
                    union = tokens[key] | tokens[other]
                    # Jaccard 为交集/并集；两个空词集合在这里约定为完全相似。
                    jaccard = len(tokens[key] & tokens[other]) / len(union) if union else 1.0
                    similarity[other] = max(similarity[other], jaccard)
        return chosen
