# 把已验证的训练和验证样本转换为官方训练器的批次接口。进化过程中只暴露这两个分区。
"""Reproduce upstream batch planning over prevalidated, normalized partitions."""

from __future__ import annotations

import random
from typing import Any

from repro.contracts import QAExample
from repro.datasets.manifests import validate_partitions
from repro.integration.source import ensure_upstream


class QADataLoader:
    def __init__(self, train: list[QAExample], val: list[QAExample], *, dataset: str) -> None:
        # 接收两套非空互斥样本和数据集名，核验分区后保存标准字典供后续加载。
        validate_partitions({"train": train, "val": val}, dataset=dataset)
        if not train or not val:
            raise ValueError("Evolution requires nonempty training and validation partitions")
        self.train_items = [example.to_dict() for example in train]
        self.val_items = [example.to_dict() for example in val]

    def setup(self, cfg: dict[str, Any]) -> None:
        # 接收上游配置参数以满足初始化接口，本加载器已持有样本，无需再配置。
        pass

    def get_train_size(self) -> int:
        # 返回当前训练分区可供抽取的题目总数。
        return len(self.train_items)

    def build_train_batch(self, batch_size: int, seed: int, **kwargs):
        # 接收批量大小与种子，在训练列表副本上随机排序，返回带题目和元信息的训练批次。
        ensure_upstream()
        from graphskillevo.datasets.base import BatchSpec

        items = list(self.train_items)
        random.Random(seed).shuffle(items)
        items = items[:batch_size]
        return BatchSpec(phase="train", split="train", seed=seed, batch_size=len(items), payload=items)

    def build_eval_batch(self, env_num: int, split: str, seed: int, **kwargs):
        # 接收上游评估分区别名、数量和种子，返回验证样本的批次描述，拒绝测试分区。
        ensure_upstream()
        from graphskillevo.datasets.base import BatchSpec

        if split not in {"val", "valid_seen", "selection"}:
            raise ValueError("Evolution dataloader exposes validation only; test is held out")
        items = list(self.val_items)
        if env_num and env_num < len(items):
            items = items[:env_num]
        return BatchSpec(phase="eval", split=split, seed=seed, batch_size=len(items), payload=items)
