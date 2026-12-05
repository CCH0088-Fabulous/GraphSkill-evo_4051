# 统一研究结果

EM、F1 使用百分数，差值使用百分点。每个种子复用相同固定测试题，均值按种子汇总。
历史 A/B 初始化与硬件不同。最新四策略的缓存对照来自 A800，新评估来自 A30，耗时按硬件查看。
同 SHA 的技能对应相同技能本体，其跨批次差异需结合评估运行环境解释。

| 面板 | 数据集 | seed | 条件 | EM % | F1 % | 秒/题 | GPU |
|---|---|---:|---|---:|---:|---:|---|
| historical-main | searchqa | 42 | no_skill | 66.00 | 73.53 | 1.285 | NVIDIA GeForce RTX 5090 |
| historical-main | searchqa | 42 | initial_skill | 64.00 | 69.77 | 5.729 | NVIDIA GeForce RTX 5090 |
| historical-main | searchqa | 42 | original | 64.00 | 69.77 | 5.729 | NVIDIA GeForce RTX 5090 |
| historical-main | searchqa | 42 | improved | 60.00 | 65.40 | 9.579 | NVIDIA A800-SXM4-80GB |
| historical-ablation-supplement | searchqa | 42 | ablation | 72.00 | 76.36 | 17.950 | NVIDIA A800-SXM4-80GB |
| historical-main | searchqa | 127 | no_skill | 64.00 | 71.59 | 2.658 | NVIDIA GeForce RTX 5090 |
| historical-main | searchqa | 127 | initial_skill | 62.00 | 70.40 | 3.075 | NVIDIA GeForce RTX 5090 |
| historical-main | searchqa | 127 | original | 62.00 | 70.40 | 3.043 | NVIDIA GeForce RTX 5090 |
| historical-main | searchqa | 127 | improved | 64.00 | 70.41 | 0.711 | NVIDIA A800-SXM4-80GB |
| historical-ablation-supplement | searchqa | 127 | ablation | 70.00 | 79.31 | 4.835 | NVIDIA A800-SXM4-80GB |
| historical-main | hotpotqa | 42 | no_skill | 62.70 | 77.68 | 2.232 | NVIDIA GeForce RTX 5090 |
| historical-main | hotpotqa | 42 | initial_skill | 61.10 | 75.11 | 1.478 | NVIDIA GeForce RTX 5090 |
| historical-main | hotpotqa | 42 | original | 63.20 | 77.31 | 3.773 | NVIDIA GeForce RTX 5090 |
| historical-main | hotpotqa | 42 | improved | 62.70 | 76.35 | 6.255 | NVIDIA A800-SXM4-80GB |
| historical-ablation-supplement | hotpotqa | 42 | ablation | 62.70 | 76.35 | 6.273 | NVIDIA A800-SXM4-80GB |
| historical-main | hotpotqa | 127 | no_skill | 64.30 | 78.97 | 2.175 | NVIDIA GeForce RTX 5090 |
| historical-main | hotpotqa | 127 | initial_skill | 60.80 | 74.43 | 1.141 | NVIDIA GeForce RTX 5090 |
| historical-main | hotpotqa | 127 | original | 63.70 | 77.76 | 3.522 | NVIDIA GeForce RTX 5090 |
| historical-main | hotpotqa | 127 | improved | 63.20 | 77.14 | 5.060 | NVIDIA A800-SXM4-80GB |
| historical-ablation-supplement | hotpotqa | 127 | ablation | 62.50 | 76.76 | 5.790 | NVIDIA A800-SXM4-80GB |
| selector-test | searchqa | 1 | original | 70.00 | 79.38 | 0.678 | NVIDIA A800-SXM4-80GB |
| selector-test | searchqa | 1 | ablation | 66.00 | 72.44 | 5.827 | NVIDIA A800-SXM4-80GB |
| selector-test | searchqa | 1 | lexical_only | 66.00 | 73.44 | 2.781 | NVIDIA A30 |
| selector-test | searchqa | 1 | improved | 66.00 | 72.44 | 7.413 | NVIDIA A30 |
| selector-test | searchqa | 2 | original | 64.00 | 69.00 | 2.927 | NVIDIA A800-SXM4-80GB |
| selector-test | searchqa | 2 | ablation | 68.00 | 74.13 | 8.077 | NVIDIA A800-SXM4-80GB |
| selector-test | searchqa | 2 | lexical_only | 66.00 | 71.00 | 6.133 | NVIDIA A30 |
| selector-test | searchqa | 2 | improved | 66.00 | 71.36 | 3.469 | NVIDIA A30 |

逐种子指标、均值与样本标准差、同技能关系、配对题 ID、来源与 SHA 在同目录 CSV/JSON。
历史额外测试入口在 JSON 的 supplementary_sources 中保留。
费用按唯一运行去重，历史费用与本批新增评估分别汇总。全组 GPU 小时目前未知，40 小时为规划上限。

相同选定技能的独立评估关系如下。

- seed 1，技能 SHA 0b1f5798886e6c98467e2f0f05dbc9ba3186fc374f95fef485c4e97a5dd763fa，ablation (NVIDIA A800-SXM4-80GB: EM 66.00%, F1 72.44%), improved (NVIDIA A30: EM 66.00%, F1 72.44%)。
- seed 2，技能 SHA 6ffb4187bdbde0a3dc7b3d6b8226c33c67400c0bcd27ab80105924788346ec61，original (NVIDIA A800-SXM4-80GB: EM 64.00%, F1 69.00%), lexical_only (NVIDIA A30: EM 66.00%, F1 71.00%)。

开发成本见 development-cost-by-run.csv，覆盖八组 P1 开发与已定位的 A/B 主比较开发运行。验证与进化阶段分别标注，历史失败尝试和额外面板的全量成本仍需结合原审计台账。
