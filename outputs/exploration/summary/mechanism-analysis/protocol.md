# 当前失败选择规则与机制分析口径

本节依据归档运行所使用的现有选择器实现。研究解释为 model_assisted_draft，B/C 复核状态为 pending_member_bc_review。机械关联与 SHA 校验已经通过，案例的因果解释仍按研究初稿使用。

## 失败池来源与刷新

每个父技能使用当次 train 评分产生预测，原始选择器取 EM 或上游 hard 小于 1e-9 的记录。当前 SearchQA 设置每次训练评估 15 题、最多反馈 3 条。验证集用于候选选择，失败反馈来自 train。

每次 select 调用重新建立当前失败集合、covered、similarity 和 chosen。后续代对当前父技能重新进行训练评分，失败池随该次预测刷新。选择器没有跨轮持续失败计数或累计难度权重。训练评分与 reflection 的两个 hook 使用同 seed 和同批记录，回放同时核对两次事件。

代码依据为 src/repro/selectors/original.py 第 14–21 行、coverage.py 第 27–47 行，以及 development_replay.py 中的 training_failure_batch 对齐检查。

## 四个条件的实际选择目标

| selector | 实际操作 |
|---|---|
| original | 固定 seed 的失败记录随机抽样 |
| ablation | 优先覆盖新的评分状态，平手保留 seeded priority |
| lexical_only | 基于问题词集合的 Jaccard 差异选择 |
| improved | 先覆盖新的评分状态，再比较词集合差异 |

评分状态由 coverage.py 第 13–19 行定义。status 非 ok 时使用原 status，正常请求的空答案使用 empty_answer，其余按 F1 大于零区分 partial_overlap 和 no_overlap。EM 为零而 F1 为一的情况也进入 partial_overlap。该 bucket 描述可观察评分症状，人工错误成因分类需要另外的开发证据。

候选 key 是“是否出现新的 signal 类型、负的最大相似度”二元组，按字典序最大化。类型新颖性优先于词面差异，完整平手沿用原随机优先顺序，第一条保留原规则的首选。失败数不超过 k 时直接返回原随机选择。

## 多样性、难度、冗余与持续失败

问题先 casefold，再用正则 `\w+` 转成去重词集合。与已选集合中每条问题分别计算 Jaccard，候选记录其最大相似度，后续倾向选择该最大值较低的记录。这里反映题面词集冗余，语义和证据关系需要研究分析另行判断。

连续 F1 分数没有进入排序 key，F1 的正零区别用于 bucket。当前规则没有显式建模问题难度，也没有按跨轮持续失败加权。父技能改变后使用新的训练评分刷新池，记录更新后选择结果及是否真的进入变异。

## 按真实代码估计复杂度

令 n 为当次评分记录数，f 为失败数，k 为反馈条数，L 为失败问题字符串总长度，W_i 为问题 i 的去重词集合。

原规则的失败过滤扫描 n 条记录，并进行 seeded sample。覆盖规则执行原规则两次以取得基准选择和失败优先顺序。f 不超过 k 时到此返回。

其余情况构造 ID、signal 和词集合，预处理时间为 O(n+L)，集合存储规模为 O(f+Σ|W_i|)。即使 diversify_questions=False，当前代码仍预先提取词集合。每轮 max 与 pending.remove 线性扫描剩余候选，总扫描时间 O(kf)。

启用词面差异时，每轮对剩余候选构造一次 union/intersection，额外代价为各轮各剩余问题的 O(|W_selected|+|W_candidate|) 之和。若用平均词集合大小 t 表示，可写为 O(n+L+kf(1+t))。未启用词面差异时没有这部分 Jaccard 更新。本估计来自 coverage.py 第 32–57 行，选择器自身无需模型请求。

## 28 个训练批次的准确含义

case-index.json 与 batch-selection.csv 的 used_by_mutation 通过 history.operator_records 中成功生成 offspring 的 selected_parents.train_eval_dir 关联。当前 48 批中 20 批有成功子代关联，28 批无成功子代关联。

失败尝试另由 retry_attempts 的 selected_parents/train_eval_dir 核对。补充检查记录在 protocol-receipt.json，区分成功关联、失败尝试关联和仅出现在训练评分中的批次。这个成功子代计数不将失败尝试自动记成成功使用。

## 案例解释范围

三个案例提供从父技能、训练失败池、实际选中 ID 与顺序、metered optimizer 请求、scope 约束、子技能差异到验证和保留决定的实际链条。other 案例只改变 Global Guidance，包含训练反馈实体示例。graph 案例的落盘过程通过锁定上游 adopt_graph 恢复父代 Global Guidance，保留其三次已计量尝试。

有益格式案例同时提升 EM/F1，图结构案例是 EM 下降、F1 上升，纯重排案例的选题集合相同。案例用于说明本次发生了什么，选择器的独立因果贡献需要结合对照、消融、固定验证集复用和生成随机性解释。
