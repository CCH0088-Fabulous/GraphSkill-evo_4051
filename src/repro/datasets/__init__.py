# 集中导出标准化问答样本和分区读取入口，供实验与逐题审计调用。
"""Dataset loading and preparation; no model or metric dependencies."""

from repro.datasets.io import load_examples, load_split, write_examples

__all__ = ["load_examples", "load_split", "write_examples"]
