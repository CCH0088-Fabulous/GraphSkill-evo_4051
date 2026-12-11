"""The inspected upstream policy: seeded random sampling of EM=0 failures."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any


class OriginalFailureSelector:
    def select(self, rows: Sequence[dict[str, Any]], *, k: int, seed: int) -> list[dict[str, Any]]:
        if k <= 0:
            return []
        failures = []
        for row in rows:
            if "em" not in row and "hard" not in row:
                raise ValueError("Failure selection needs the em or upstream hard score")
            # 优先用本项目的 EM，兼容上游同义的 hard 字段；近零分数视为失败。
            score = float(row["em"] if "em" in row else row["hard"])
            if score < 1e-9:
                failures.append(row)
        # 局部随机数生成器保证相同输入与 seed 可复现；无放回抽样，最多取全部失败。
        return random.Random(seed).sample(failures, k=min(k, len(failures)))
