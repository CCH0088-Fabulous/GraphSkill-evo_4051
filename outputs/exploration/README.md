# 初步探索结果

成员 B 的历史实验、四策略开发材料和小型汇总集中在本目录。统一输出根由仓库根目录 `config.yaml` 的 `experiment.output_root` 设置。

## 共享汇总入口

| 材料 | 入口 | 当前证据范围 |
|---|---|---|
| Nov27 双数据集比较 | [逐种子成绩与成本](summary/member-b-nov27/results-by-seed.csv)、[冻结设置](summary/member-b-nov27/frozen.json) | 保存原历史报告值和配置，当前整理核对源文件 SHA-256 |
| SearchQA 四策略开发 | [八组摘要](summary/searchqa-dev-ablation-dec02/results.json)、[四份新增验证摘要](summary/searchqa-dev-ablation-dec02/) | original/ablation 旧四组已有历史重算，lexical_only/improved 新四组待重新审计 |
| 历史额外测试 | [fresh200 汇总](summary/historical/searchqa-fresh200-dec01/results.json)、[seed-replication 汇总](summary/historical/searchqa-seed-replication-1130/results.json) | 保留原测试设计、种子、样本量和报告值 |

[来源索引](summary/index.json)记录每份文件的原始位置、当前完整记录路径、字节数、SHA-256、所属阶段与验证范围。表内成绩、延迟和成本应结合相应冻结配置及实际账本解释。历史方案的划分、种子和预算各有来源记录，比较时先核实实验条件。

## 完整记录路径

本目录下的 `member-b-nov27/`、`searchqa-dev-ablation-dec02/`、`searchqa-seed-replication-1130/`、`searchqa-fresh200-dec01/` 和 `searchqa-reserve-dec02/` 保留各自原布局。原始快照位于服务器 `/home/user01/graphskill-b-1127/repo/outputs/`。共享文件保留原始字节，其历史绝对路径用于来源追溯，当前位置见索引的 `raw_path`。

逐题预测、参考答案、训练反馈轨迹及请求账本均可在完整记录中追溯。测试材料供冻结结果描述分析，选择器和技能开发使用 train/val 材料。

## C 待重新核验的四组

八个 evolution/validation 原始目录现已找到，每个目录均有 `source.json`，其 `run_summary.json` 标为 completed。索引的 `pending_member_c_reviews` 列出八条当前路径。这些结构检查与成绩重新审计分别记录。

| 组 | evolution 运行号 | validation 运行号 |
|---|---|---|
| seed-1-lexical_only | `20261202T084617991617Z-0989ec` | `20261202T090648983187Z-d9874b` |
| seed-1-improved | `20261202T090823540018Z-73305f` | `20261202T092520677110Z-e157e3` |
| seed-2-lexical_only | `20261202T092659317780Z-e02f72` | `20261202T095059034365Z-0fd2cd` |
| seed-2-improved | `20261202T095204757041Z-e86495` | `20261202T101350332230Z-dd7bd9` |

C 接续检查固定 val ID、技能和模型身份、来源与预算账本，再重算 EM/F1。23/30、22/30 当前沿用原摘要的报告状态。lexical_only 的历史 condition 为 ablation，分析分组需同时读取 `evolution.selector`。来源复制 SHA 校验只覆盖文件完整性，本次整理的指标状态在每条索引中注明。
