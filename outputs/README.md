# 结果目录

结果集中在本仓库的 `outputs/`，分为两个子目录。主要结果、比较条件与审计链接见[实验结果总览](00_结果总览.md)。

| 目录 | 内容 | Git 浏览入口 |
|---|---|---|
| `reproduction/` | A 的基础复现、固定开发与测试批次、原有审计 | [基础复现说明](reproduction/README.md) |
| `exploration/` | B 的方法比较、消融、额外面板及流程验收 | [初步探索说明](exploration/README.md) |

每组的 `summary/` 提供可直接分析的小型 JSON、CSV 和开发技能图。[导入收据](import-receipt.json)记录来源、文件数量和校验范围。原始运行记录位于组内原有子目录，`summary/index.json` 将每份共享文件映射到对应原始位置。

```text
outputs/
├── reproduction/
│   ├── README.md
│   ├── summary/
│   ├── linux-transformers/
│   ├── reports/
│   └── handoff-manifests/
└── exploration/
    ├── README.md
    ├── summary/
    ├── member-b-nov27/
    ├── searchqa-dev-ablation-dec02/
    ├── searchqa-seed-replication-1130/
    ├── searchqa-fresh200-dec01/
    ├── searchqa-reserve-dec02/
    ├── pilot-check/
    └── handoff-b-to-c/
```

[固定 50 题的 A30 环境复核](exploration/summary/same-environment/README.md)只新增 original 的 100 次 QA，复用旧 combined；主表、配对四格、区间与历史 GPU 缺证说明集中保存。

## 新结果写入

`config.yaml` 的 `experiment.output_root` 默认为 `outputs/reproduction`。初步探索使用同文件的 `exploration` 预设。先检查实际配置。

```bash
python -m repro show-config --config config.yaml
python -m repro show-config --config config.yaml --preset exploration
```

`run`、`evaluate` 可同样选择预设，脚本入口也可使用 `--set experiment.output_root=outputs/exploration`。命令行显式路径覆盖继续可用。离线检查、pilot 和示例分别在生效根目录下追加 `offline/`、`pilot-check/` 和 `qwen35-example/`。离线及 pilot 记录保留其基础设施检查标签。

`--test-from-batch` 和 `--resume-heldout` 沿用冻结源计划中的模型、数据与输出路径。历史批次迁移重跑前，需要核对这些路径和来源身份。当前两组目录用于集中现有证据及从当前配置新建的运行。

## 来源与验证

A 的两个结果 ZIP、旧仓库 `outputs/` 和 B-to-C 交接材料按原字节导入。旧目录与 A 开发包重叠的 30 个文件逐项 SHA-256 一致，共享同一目的文件。导入共形成 210,398 个文件，包含 210,396 个原始证据文件及两份 A 交接清单。

导入校验覆盖来源、目的文件字节和冻结清单。A 的指标审计沿用原审计结论。B 的八组开发结果已完成指标、来源、技能、账本与反馈回放核验，见[开发验收](exploration/summary/development-audit/audit-results.json)。C 的研究解释与人工复核另行记录。每组索引明确记录这些验证范围。

原始文件中的历史绝对路径与当时配置保留在证据内，当前入口由索引给出。开发反馈使用 train/val 材料，测试资料用于冻结评估与描述性分析。

Git 收录本页、两组说明、精选小结果、索引及导入收据。原始运行文件按需另外交接，复制时保留完整组内目录和校验记录。
