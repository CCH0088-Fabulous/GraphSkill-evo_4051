# 既有开发反馈的实际变异链

本报告是待 B/C 复核的研究分析初稿。机械链条、指标关联和来源哈希验证通过。报告读取 seed 1、2 四策略的既有 SearchQA train/val 原件。三个案例均来自 Dec02 improved 运行，材料选择依据训练反馈和候选验证记录。生成时模型请求为 0，来源文件前后 SHA-256 一致。案例索引见 [case-index.json](case-index.json)，逐文件来源校验见 [source-sha256.json](source-sha256.json)。

## 案例入口

| 案例 | 运行与子代 | 相对同父代原规则回放 | 父代到子代验证 EM | EM 百分点变化 | F1 百分点变化 | 当轮决定 |
|---|---|---|---|---:|---:|---|
| [有益的指导文本变异](cases/beneficial-format/case.json) | seed-2-improved / g0003_i0000 | membership_change | 19/30 → 22/30 | +10.00 | +8.22 | 保留 |
| [EM下降、F1上升的图结构变异](cases/degraded-graph/case.json) | seed-2-improved / g0003_i0001 | membership_change | 19/30 → 18/30 | -3.33 | +2.67 | 淘汰 |
| [纯重排反馈的有益变异](cases/beneficial-reorder/case.json) | seed-1-improved / g0001_i0001 | order_only | 19/30 → 23/30 | +13.33 | +8.33 | 保留 |

## 反馈选择是否真的进入变异

八组共有 48 个训练评分批次，其中相对同父代、同批预测的原规则回放有 14 批换题、4 批仅重排。28 批没有对应成功解析的 mutation 子代。换题批中 5 批实际进入 mutation，仅重排批中 4 批实际进入 mutation。逐批记录见 [batch-selection.csv](batch-selection.csv)。这里的未进入变异按 history 的 selected_parents 与实际子代关联定义，保留这一分母可避免把每次选题变化都解释为有效干预。

每个案例保存父技能、当时完整训练失败池、选中 ID 与顺序、实际优化器请求和计量 call_id、父子技能 diff、候选内部图、固定 30 道验证题的分数变化及 history 保留决定。请求中的 Trajectory ID 顺序与两次选择 hook 事件核对一致。候选先经过锁定上游的 adopt_other 或 adopt_graph 约束后落盘。生成器离线重放同一纯文本函数，结果与实际子技能逐字节一致。原始提案单独保存在 candidate-before-scope.md，避免把提案中被恢复的 Global Guidance 当成实际修改。

## 同父代与同反馈的两种结果

seed 2 第三轮使用父代 g0001_i0000。15 条训练预测中 8 条 EM=0，选择器将原规则中的 80437ec671f24947ba2ee4c4c40957b7 换成 bb9262401a7d4fddb761e356ac024c4c，另两条 ID 与顺序保持该次实际记录。

mutation_other 子代 g0003_i0000 的验证 EM 从 19/30 到 22/30，并被保留。实际变化集中在 Global Guidance 的精确格式匹配要求，同时直接举出 shanty、George Bush、Minsk 等本次训练反馈中的实体示例。其 Node Lists 和 Task Graphs 继续为空。该次变异改对 4 道 val 题、改错 1 道，F1 从 71.11% 到 79.33%。该观察支持描述指导文本发生了何种修改，训练示例具体化与更一般格式规则各自的作用仍需保持解释边界。

mutation_graph 子代 g0003_i0001 使用同一父代、同一反馈，验证 EM 从 19/30 到 18/30，并被淘汰。实际档案显示 Global Guidance 保持父代内容，新增 Locate Entities、Filter Candidates、Format Final Answer 三个节点及 Direct Extraction、List Parsing 两个工作流。本例 F1 从 71.11% 到 73.78%，改对 1 道 val 题、改错 2 道，EM下降的表述特指用于候选选择的 EM。该候选经过三次已计量请求，其中两次重试，最终响应与 history 逐字匹配。完整请求和重试 token 均在案例文件中保留。

同一反馈产生有益和退化子代，说明观察到的选题变化、算子、生成内容与验证保留需要逐环节说明。两个算子生成不同内容，这组观察没有单独隔离选择器的因果效应。

## 只重排也需要如实记录

seed 1 第一轮 improved 的三条选中 ID 集合与同父代原规则回放相同，顺序发生变化。mutation_graph 子代 g0001_i0001 将空节点与任务图扩展为四个节点、两个工作流，验证从 19/30 到 23/30并被保留。该案例的真实干预属于顺序变化，报告保留这一类别，避免写成新增了不同训练案例。

## 使用与复核

所有 case.json 中的 gained_validation_ids、lost_validation_ids 和分差来自同一固定 30 道 val ID。训练失败池位于各案例的 failure-pool.json。实际提示为 optimizer-user-prompt.txt，原始请求 JSON 包括成功响应与相关重试。内部图是技能声明的流程，当前问答实现通过一次生成使用技能提示，节点图不代表已观测到逐节点执行。

运行本目录 generate.py 会在 mechanism-analysis 下创建新的独立报告目录。已有原件通过只读路径引用，来源身份、指标重算与请求到响应的关联在生成时校验。研究结论仍需同时考虑验证选优、两个种子复用固定题集和生成随机性。

## Selection protocol

[Current pool, objectives, difficulty, refresh and complexity](protocol.md)
