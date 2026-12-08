# 固定 50 题的 A30 环境复核

[完整报告](20261208T031509044766Z/report.md)复用旧 A30 combined（代码名 improved）的两组结果，只新增 original 的 seeds 1、2，各 50 题。新增 100 次 QA，复用 100 条预测，没有再次选技能、调参或增加测试 ID。

| seed | original EM/F1 % | combined EM/F1 % | ΔEM pp | 得题 | 失题 |
|---|---|---|---|---|---|
| 1 | 70.00 / 79.38 | 66.00 / 72.44 | -4.00 | 1 | 3 |
| 2 | 66.00 / 71.00 | 66.00 / 71.36 | 0.00 | 1 | 1 |
| 均值 | 68.00 / 75.19 | 66.00 / 71.90 | -2.00 | 1 | 2 |

平均 ΔEM 的 95% 区间为 **[-7.00, 3.00] pp**。同题先跨两个种子求平均差，再按 50 个唯一 ID bootstrap 5,000 次，种子 4051。100 条预测不等于 100 道独立题；得失数的均值行按种子平均。当前固定子集没有显示 combined 的优势，不能外推为独立泛化结论。

旧 A30 的 MIG 模式、CUDA 设备映射和 GPU UUID 未记录，用户明确要求复用旧分数，故披露为有保留复用，不声称已逐项证明 GPU 配置完全一致。完整模型指纹、核心软件快照、108 个安装锁版本、执行/评分源码和全部旧 combined 提示/生成请求均核对匹配。

seed 2 新 original 与旧 A30 lexical-only 技能逐字节相同，50 题答案字符串及 EM/F1 全部一致，均为 66.00%/71.00%。该控制证据不识别旧 A800 到 A30 分差的具体成因，不计为新增模型调用。

## 结果文件

- [主表与四格](20261208T031509044766Z/main-table.csv)
- [逐题配对分数](20261208T031509044766Z/paired-by-question.csv)
- [调用和 token 账本](20261208T031509044766Z/run-accounting.csv)
- [来源与评分审计](20261208T031509044766Z/audit.json)
- [有序测试 ID、技能/评分器哈希、参数和冻结协议](20261208T031509044766Z/protocol-freeze.json)
- [同技能对照](20261208T031509044766Z/same-skill-control.json)
- [文件校验清单](20261208T031509044766Z/manifest.json)

完整原始新运行在 outputs/exploration/same-environment/20261208T031509044766Z/。首次 QA 前已冻结 plan；launch.json 记录其 SHA。临时服务已退出，新增调用无失败、重试、截断、pending 或未知 usage。墙钟 529.78 秒不是独占 GPU 小时。

## 复算入口

config.yaml 的 same-environment 预设指定输出根，根配置仍保持 allow_test=false；仅冻结 job config 允许本次测试。

    python scripts/prepare_same_environment.py --accept-missing-historical-gpu
    python scripts/run_same_environment.py --plan <new-batch>/plan.json

准备步骤不执行 QA，复用选项明确接受缺失的历史 GPU 元数据，已知硬不匹配仍会被拒绝。已完成批次拒绝重复启动和自动重跑。审计 API 为 repro.evaluation.same_environment.audit_same_environment(batch_path)，保留原始文件并创建新报告。

此前独立 200 题仅比较 coverage-only 与 original（72%→74%，配对 p=.216）；本次没有追加 combined 新 ID 实验或恢复暂停的 1,150 题任务。
