"""Small subclass adaptations: bounded offspring scheduling and artifact exports."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from repro.integration.source import ensure_upstream

ensure_upstream()

import graphskillevo.trainer as upstream_trainer  # noqa: E402
from graphskillevo.trainer import EvolutionarySkillTrainer  # noqa: E402

from repro.artifacts import RunStore  # noqa: E402
from repro.integration.model_bridge import OptimizerBridge  # noqa: E402
from repro.visualization import lineage_to_mermaid, skill_to_mermaid  # noqa: E402


# 父代抽样与幸存者选择沿用上游；子类只补充尝试边界、算子调度和证据导出。
class BoundedTrainer(EvolutionarySkillTrainer):
    def __init__(
        self, *args, bridge: OptimizerBridge, store: RunStore,
        operator_schedule: list[str], new_candidates: int, max_operator_attempts: int = 6, **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.bridge, self.store = bridge, store
        self.schedule, self.new_candidates = operator_schedule, new_candidates
        self.max_operator_attempts = max_operator_attempts
        self._archived: set[str] = set()
        self._lineage: dict[str, dict[str, Any]] = {}

    def _initialize_population(self, operators):
        # 初始化也可能生成无效图，必须纳入与后续繁殖相同的有界调用机制。
        with self.bridge.phase("initialization", self.max_operator_attempts):
            return super()._initialize_population(operators)

    def _generate_offspring(self, operators, ranked_population, weights, *, generation):
        # 用累计新候选数推进循环下标，使算子跨代轮转，不受保留种群大小影响。
        start = (generation - 1) * self.new_candidates
        schedule = [
            self.schedule[(start + index) % len(self.schedule)] for index in range(self.new_candidates)
        ]
        self.store.record_event("operator_schedule", generation=generation, operators=schedule)
        # Keep upstream generation, parent sampling, scope enforcement, and retry records intact.
        # Only replace the sequence for this invocation; retained population size remains independent.
        # 临时补丁只改变本次子代的算子序列，父类仍负责产生候选及其重试记录。
        with (
            self.bridge.phase(f"generation_{generation}", self.max_operator_attempts * self.new_candidates),
            patch.object(upstream_trainer, "child_operator_sequence", lambda population_size: schedule),
        ):
            offspring, records = super()._generate_offspring(
                operators, ranked_population, weights, generation=generation,
            )
        # 在幸存者筛选前归档全部子代，淘汰个体也保留可追溯的技能与谱系。
        for individual in offspring:
            self._archive(individual)
        return offspring, records

    def _archive(self, individual) -> None:
        record = individual.to_record()
        self._lineage[individual.id] = record
        # 同一 ID 可能多次出现在种群中；更新谱系但只写一次技能实体。
        if individual.id in self._archived:
            return
        self.store.save_skill(
            individual.id, individual.content,
            origin=individual.origin, generation=individual.generation, parent_ids=individual.parent_ids,
            upstream_hash=individual.hash,
        )
        self.store.save_text(f"graphs/{individual.id}.mmd", skill_to_mermaid(individual.content))
        self._archived.add(individual.id)

    def _save_population(self, population, *, generation):
        # 先执行上游持久化，再追加本项目证据；此处不改变种群选择结果。
        super()._save_population(population, generation=generation)
        for individual in population:
            self._archive(individual)
        if generation == 0:
            self.store.record_history({
                "generation": 0, "population": [item.to_record() for item in population],
            })
        elif self.history and self.history[-1]["generation"] == generation:
            record = self.history[-1]
            retained = {item.id for item in population}
            # 用最终种群 ID 标记子代是否保留，供谱系图解释每代的去留。
            for child in record["offspring"]:
                self._lineage[child["id"]] = {**child, "retained": child["id"] in retained}
            self.store.record_history(record)

    def export_lineage(self) -> None:
        self.store.save_text("graphs/lineage.mmd", lineage_to_mermaid(self._lineage.values()))
