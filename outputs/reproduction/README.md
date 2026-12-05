# 基础复现结果

成员 A 的 SearchQA、HotpotQA 基础条件结果集中在本目录。统一输出根由仓库根目录 `config.yaml` 的 `experiment.output_root` 设置。

## 共享汇总入口

| 数据集 | 便于分析的文件 | 开发与测试批次 |
|---|---|---|
| SearchQA | [均值与样本标准差](summary/searchqa/aggregate.csv)、[逐种子指标](summary/searchqa/per-seed.csv)、[配对 EM](summary/searchqa/paired-em.csv)、[审计结果](summary/searchqa/audit-results.json) | [开发摘要](summary/searchqa/development-summary.json)、[冻结测试摘要](summary/searchqa/heldout-summary.json) |
| HotpotQA | [审计结果与逐种子、配对、成本统计](summary/hotpotqa/audit-results.json) | [开发摘要](summary/hotpotqa/development-summary.json)、[冻结测试摘要](summary/hotpotqa/heldout-summary.json) |

[SearchQA 技能图](summary/searchqa/graphs/)和[HotpotQA 演化图](summary/hotpotqa/graphs/)来自开发阶段。机器可读的[来源索引](summary/index.json)给出每份文件的来源、当前完整记录路径、字节数、SHA-256 和验证范围。

## 完整记录路径

| 用途 | 路径 |
|---|---|
| SearchQA 开发 | `linux-transformers/formal/20261106T062905782349Z-a93345/` |
| SearchQA 冻结测试 | `linux-transformers/heldout-searchqa/20261106T071330771928Z-9e2604/` |
| HotpotQA 开发 | `linux-transformers/provisional-hotpotqa/20261105T072112040851Z-f6995e/` |
| HotpotQA 冻结测试 | `linux-transformers/heldout-hotpotqa/20261105T112146929163Z-4a94eb/` |
| 历史审计与分析文件 | `reports/searchqa-linux/20261106T074952Z/`、`reports/linux-audit/20261106T031855Z/` |

这些路径相对于本目录。原始交接包为服务器项目父目录的 `results-dev.zip` 和 `results-test.zip`。汇总文件保留原始字节，文件内的历史绝对路径用于追溯当时环境，当前完整记录位置以索引中的 `raw_path` 为准。

## 分析范围

SearchQA 使用固定 100/30/50，HotpotQA 使用固定 300/150/1000。两个数据集的种子均为 0、42、127。同一数据集跨种子复用固定题集，统计解释需保留这一条件。EM/F1、延迟和调用成本应一起查看。

A 的历史逐题审计已通过，结果保存在上述审计 JSON 中。本次复制校验核对 ZIP 内交接清单的 SHA-256，并检查共享副本与来源字节一致。指标审计的范围和文件传输完整性的范围分别记在索引中。

C 可从逐种子表与配对统计开始复核和汇报。开发失败材料在完整记录的 `reports/` 下。冻结测试结果用于最终描述分析，方法、提示、选择器与技能开发继续使用 train/val 材料。

## 完整开发失败清单

[清单校验与统计](summary/development-failures/inventory.json)覆盖最终选中技能的全部 540 条开发预测。SearchQA 有 33 条失败、14 个唯一题 ID，HotpotQA 有 126 条失败、51 个唯一题 ID。

原始 CSV、生成脚本和逐题证据映射在 `reports/development-failures/20261205T151133+0800-dee232/`。后续[完整分析初稿](summary/development-failure-analysis/analysis.md)、[分类定义](summary/development-failure-analysis/taxonomy.json)及[统计](summary/development-failure-analysis/inventory.json)已覆盖全部失败行。共享目录同时提供两份 annotated CSV、技能级诊断、20 行助手抽查及生成脚本，便于 C 开始复核。所有原 gold、EM/F1 保留，来源和六份技能已核验。

材料为 `model_assisted_draft`，人工状态仍为 `pending_member_c_review`。三个种子复用各数据集固定验证题集，无法确认的原因单列，参考冲突候选保持原评分。
