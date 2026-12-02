# 成员 B 的冻结测试结果

以下 EM 和 F1 均为百分数。每个数据集的三个种子使用同一组测试题。原方法运行于 RTX 5090，改进与消融运行于 A800 MIG 3g.40gb。采样及延迟均可能受硬件影响。

| 数据集 | 种子 | 策略 | 验证 EM | 测试 EM | 原方法 EM | 测试 F1 | 原方法 F1 | 改对 | 改错 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| searchqa | 42 | improved | 63.33 | 60.00 | 64.00 | 65.40 | 69.77 | 2 | 4 |
| searchqa | 42 | ablation | 63.33 | 72.00 | 64.00 | 76.36 | 69.77 | 4 | 0 |
| searchqa | 127 | improved | 63.33 | 64.00 | 62.00 | 70.41 | 70.40 | 2 | 1 |
| searchqa | 127 | ablation | 60.00 | 70.00 | 62.00 | 79.31 | 70.40 | 4 | 0 |
| hotpotqa | 42 | improved | 72.67 | 62.70 | 63.20 | 76.35 | 77.31 | 42 | 47 |
| hotpotqa | 42 | ablation | 72.67 | 62.70 | 63.20 | 76.35 | 77.31 | 42 | 47 |
| hotpotqa | 127 | improved | 72.00 | 63.20 | 63.70 | 77.14 | 77.76 | 45 | 50 |
| hotpotqa | 127 | ablation | 70.00 | 62.50 | 63.70 | 76.76 | 77.76 | 44 | 56 |

## 按预设尝试上限结束的开发运行

计划 12 组，8 组产生可测试的技能，4 组未产生。下列组的测试 EM/F1 缺失，各组实际消耗单列。

- hotpotqa-0-ablation，Operator phase 'initialization' exhausted 6 attempts。共 6 次调用，输入 9320、输出 12317 token。
- hotpotqa-0-improved，Operator phase 'initialization' exhausted 6 attempts。共 6 次调用，输入 9320、输出 12317 token。
- searchqa-0-ablation，Operator phase 'initialization' exhausted 6 attempts。共 6 次调用，输入 8768、输出 9933 token。
- searchqa-0-improved，Operator phase 'initialization' exhausted 6 attempts。共 6 次调用，输入 8768、输出 9933 token。

## 消融与成本

下表仅对比较双方均有成绩的种子计算配对均值，失败可能影响该均值的代表性。EM 和 F1 以百分点表示。调用和生成 token 为进化、独立验证、冻结测试三阶段之和，再对种子取均值。

| 数据集 | 比较 | 可配对种子数 | Δ EM | Δ F1 | Δ 调用 | Δ 生成 token |
|---|---|---:|---:|---:|---:|---:|
| searchqa | improved − original | 2 | -1.00 | -2.18 | +13.00 | -6577.00 |
| searchqa | ablation − original | 2 | +8.00 | +7.74 | -2.00 | +23026.00 |
| searchqa | improved − ablation | 2 | -9.00 | -9.93 | +15.00 | -29603.00 |
| hotpotqa | improved − original | 2 | -0.50 | -0.79 | +76.00 | -102116.50 |
| hotpotqa | ablation − original | 2 | -0.85 | -0.98 | +76.50 | -97870.00 |
| hotpotqa | improved − ablation | 2 | +0.35 | +0.19 | -0.50 | -4246.50 |

## 训练反馈与候选修改

下面按最小、零、最大验证 EM 差值各展示至多一个实际变异。只纳入实际选题集合与原规则回放不同的父代。同一父代、同一批预测上的回放用于确认选题差异。子代相对父代的分差描述这一次修改，种子间采样和整条进化路径也会影响最终结果。

- searchqa / improved 共 12 批，其中 10 批换题，5 批的父代随后用于产生成功解析的变异候选。
  - 下降样例，seed 42，父代评估 `upstream/generations/generation_0001/evaluations/g0000_i0000/eval_train`，子代 `g0001_i0001`，验证 EM 变化 -13.33 个百分点，淘汰。
  - 持平样例，seed 127，父代评估 `upstream/generations/generation_0003/evaluations/g0002_i0001/eval_train`，子代 `g0003_i0001`，验证 EM 变化 +0.00 个百分点，淘汰。
  - 上升样例，seed 127，父代评估 `upstream/generations/generation_0003/evaluations/g0000_i0000/eval_train`，子代 `g0003_i0000`，验证 EM 变化 +10.00 个百分点，保留。
- searchqa / ablation 共 12 批，其中 8 批换题，3 批的父代随后用于产生成功解析的变异候选。
  - 下降样例，seed 42，父代评估 `upstream/generations/generation_0003/evaluations/g0001_i0001/eval_train`，子代 `g0003_i0001`，验证 EM 变化 -10.00 个百分点，淘汰。
  - 持平样例，seed 42，父代评估 `upstream/generations/generation_0001/evaluations/g0000_i0000/eval_train`，子代 `g0001_i0000`，验证 EM 变化 +0.00 个百分点，淘汰。
  - 上升样例，seed 42，父代评估 `upstream/generations/generation_0001/evaluations/g0000_i0000/eval_train`，子代 `g0001_i0001`，验证 EM 变化 +3.33 个百分点，保留。
- hotpotqa / improved 共 12 批，其中 4 批换题，2 批的父代随后用于产生成功解析的变异候选。
  - 本组未观察到下降样例。
  - 本组未观察到持平样例。
  - 上升样例，seed 127，父代评估 `upstream/generations/generation_0003/evaluations/g0002_i0000/eval_train`，子代 `g0003_i0000`，验证 EM 变化 +2.67 个百分点，保留。
- hotpotqa / ablation 共 12 批，其中 0 批换题，0 批的父代随后用于产生成功解析的变异候选。
  - 本组未观察到下降样例。
  - 本组未观察到持平样例。
  - 本组未观察到上升样例。

单题核对见 paired-predictions.csv，逐种子计量见 results-by-seed.csv。各条件 feedback-trace.json、history.jsonl 和 operators 目录保存实际训练题、提示、新技能正文及保留决定。
