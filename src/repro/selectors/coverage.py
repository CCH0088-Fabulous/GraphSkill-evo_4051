"""Choose complementary observations from one scored training rollout."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from repro.selectors.original import OriginalFailureSelector


def feedback_signal(row: dict[str, Any]) -> str:
    """Observable scoring outcomes, never inferred causes of an error."""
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
        if k <= 0:
            return []
        if any(row["split"] != "train" for row in rows):
            raise ValueError("Failure feedback must come from training")
        original = OriginalFailureSelector()
        baseline = original.select(rows, k=k, seed=seed)
        failures = original.select(rows, k=len(rows), seed=seed)
        if len(failures) <= k:
            return baseline
        # Seeded priority preserves the baseline's first choice and breaks exact ties.
        priority = [row["id"] for row in baseline]
        by_id = {row["id"]: row for row in failures}
        if len(by_id) != len(failures):
            raise ValueError("Duplicate training failure ID")
        pending = list(dict.fromkeys([*priority, *by_id]))
        signals = {key: feedback_signal(row) for key, row in by_id.items()}
        tokens = {key: set(re.findall(r"\w+", row["question"].casefold())) for key, row in by_id.items()}
        covered: set[str] = set()
        similarity = dict.fromkeys(pending, 0.0)
        chosen = []
        for _ in range(k):
            key = max(pending, key=lambda i: (self.cover_types and signals[i] not in covered, -similarity[i]))
            pending.remove(key)
            chosen.append(by_id[key])
            covered.add(signals[key])
            if self.diversify_questions:
                for other in pending:
                    union = tokens[key] | tokens[other]
                    jaccard = len(tokens[key] & tokens[other]) / len(union) if union else 1.0
                    similarity[other] = max(similarity[other], jaccard)
        return chosen
