# 初步探索结果

成员 B 的历史实验、四策略开发材料和小型汇总集中在本目录。统一输出根由仓库根目录 `config.yaml` 的 `experiment.output_root` 设置。

## 共享汇总入口

| 材料 | 入口 | 当前证据范围 |
|---|---|---|
| Nov27 双数据集比较 | [逐种子成绩与成本](summary/member-b-nov27/results-by-seed.csv)、[冻结设置](summary/member-b-nov27/frozen.json) | 保存原历史报告值和配置，当前整理核对源文件 SHA-256 |
| SearchQA 四策略开发 | [八组摘要](summary/searchqa-dev-ablation-dec02/results.json)、[四份新增验证摘要](summary/searchqa-dev-ablation-dec02/) | 八组已完成 P1 原始开发证据验收，见[重算表](summary/development-audit/summary.csv) |
| 历史额外测试 | [fresh200 汇总](summary/historical/searchqa-fresh200-dec01/results.json)、[seed-replication 汇总](summary/historical/searchqa-seed-replication-1130/results.json) | 保留原测试设计、种子、样本量和报告值 |

[来源索引](summary/index.json)记录每份文件的原始位置、当前完整记录路径、字节数、SHA-256、所属阶段与验证范围。表内成绩、延迟和成本应结合相应冻结配置及实际账本解释。历史方案的划分、种子和预算各有来源记录，比较时先核实实验条件。

## 完整记录路径

本目录下的 `member-b-nov27/`、`searchqa-dev-ablation-dec02/`、`searchqa-seed-replication-1130/`、`searchqa-fresh200-dec01/` 和 `searchqa-reserve-dec02/` 保留各自原布局。原始快照位于服务器 `/home/user01/graphskill-b-1127/repo/outputs/`。共享文件保留原始字节，其历史绝对路径用于来源追溯，当前位置见索引的 `raw_path`。

逐题预测、参考答案、训练反馈轨迹及请求账本均可在完整记录中追溯。测试材料供冻结结果描述分析，选择器和技能开发使用 train/val 材料。

## 已完成的开发证据验收

八组开发结果共 240 条独立验证预测已逐题重算通过。[完整验收](summary/development-audit/audit-results.json)同时核对固定数据、模型、技能、来源、初始化、预算账本与反馈回放，原件前后哈希一致。四组新增策略的原始运行号如下。

| 组 | evolution 运行号 | validation 运行号 |
|---|---|---|
| seed-1-lexical_only | `20261202T084617991617Z-0989ec` | `20261202T090648983187Z-d9874b` |
| seed-1-improved | `20261202T090823540018Z-73305f` | `20261202T092520677110Z-e157e3` |
| seed-2-lexical_only | `20261202T092659317780Z-e02f72` | `20261202T095059034365Z-0fd2cd` |
| seed-2-improved | `20261202T095204757041Z-e86495` | `20261202T101350332230Z-dd7bd9` |

improved 相对 original，seed 1 改对 2、改错 0，seed 2 改对 3、改错 1。平均验证 EM 为 75.00% 对 68.33%，F1 为 81.00% 对 79.33%；seed 2 的 F1 持平。两个种子重复使用同一批 30 题。

旧四组运行于 Nov30，新增四组运行于 Dec02。两批模型、解码、固定数据、初始化和预算一致，捕获源码分别匹配 64/64 与 66/66 项。显存与利用率采样保持原记录的缺失状态。lexical_only 使用 ablation condition，验收按 selector 区分。

## 反馈机制与选择规则

[三条真实反馈链](summary/mechanism-analysis/README.md)、[选择规则与复杂度](summary/mechanism-analysis/protocol.md)及[48 批训练选题统计](summary/mechanism-analysis/batch-selection.csv)已经整理。小型案例包包含实际请求、重试、父子技能和图，机械关联与来源哈希核验通过，研究解释为 `draft_pending_member_bc_review`。

14 批发生换题、4 批仅重排，其中分别有 5/4 批关联成功 mutation。三个案例保留正面和混合指标结果；验证选优、固定题重复、生成随机性及不同算子仍需结合对照解释。B/C 人工复核另行记录。

## 冻结测试与统一主表

[新增冻结测试](summary/selector-heldout/batch-summary.json)完成 seed 1/2 的 improved 与 lexical_only 各 50 次评估；[原始评分及调用审计](summary/selector-heldout/audit-results.json)通过，临时服务已退出。新增 200 条评估只覆盖原固定 50 道唯一 test 题，没有重新进化或按测试改方法。四组 EM 均为 66%，历史 original/ablation 的两种子平均 EM 均为 67%。

[统一研究表](summary/research-summary/report.md)按双数据集主比较、四策略冻结测试和补充面板呈现 EM/F1、配对变化、硬件及实际成本。同技能跨批次可有不同评分，初始化、软件和硬件差异均保留；当前证据没有显示稳定泛化收益。完整组 GPU 总账仍未知，1,150 题任务继续暂停。

## 固定 50 题的 A30 环境复核（2026-12-08）

[新报告与冻结协议](summary/same-environment/README.md)复用旧 combined，只新增 original 的 seeds 1/2 共 100 次 QA。均值 EM 为 original 68.00%、combined 66.00%，差值 -2.00 pp（95% 问题簇区间 -7.00 至 3.00）；F1 分别为 75.19%/71.90%。旧 GPU 的 MIG/映射/UUID 缺证按用户授权披露，不声称全部配置严格匹配。所有本次调用完整计量，临时服务已退出。
