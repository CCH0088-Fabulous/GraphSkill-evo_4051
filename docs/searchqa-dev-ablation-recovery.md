# SearchQA 四策略开发材料恢复

2026-12-05 更新。八组开发证据已完成 P1 离线验收，共 240 条独立验证预测逐题重算通过。新增 improved 的 23/30、22/30 已由对应原始预测、源码、技能和账本核验。见[验收报告](../outputs/exploration/summary/development-audit/audit-results.json)、[逐组结果](../outputs/exploration/summary/development-audit/summary.csv)和[初步探索入口](../outputs/exploration/README.md)。

以下保留 2026-12-04 部分恢复时的检查结论和历史路径，缺件描述对应当时状态。

2026-12-04 收到 `GraphSkill_B_SearchQA_DevAblation_Partial.zip`。当前状态为**部分证据恢复**：四策略实现和历史入口已找到，旧四组成绩可逐题重算；新增四组只有摘要与派生训练轨迹，尚不能独立验证组合策略的 23/30、22/30。

## 文件位置与来源

- [原始 ZIP](../outputs/handoffs/member-b-searchqa-dev-ablation-partial-20261204/GraphSkill_B_SearchQA_DevAblation_Partial.zip)已移入 `outputs/handoffs/`；完整解包副本在同目录的 `package/`，包含原始交接说明、执行命令、校验清单和重建源码快照。
- ZIP 的 SHA-256 为 `0dc8744326849ca3d38abe7403033673e02864dfcc7567811583265659f3dba8`；随包清单覆盖的 102 个文件全部通过校验。
- 20 个计划、摘要、轨迹、日志及入口文件已按原路径恢复到 `outputs/searchqa-dev-ablation-dec02/` 和 `outputs/searchqa-seed-replication-1130/`。
- 从先前已验证的 `GraphSkill_B-to-C_Rounds1-2.zip` 恢复了旧四组 evolution/validation 及选择凭证，共 259 个文件。逐文件来源和 SHA-256 见[恢复凭证](../outputs/handoffs/member-b-searchqa-dev-ablation-partial-20261204/restore-receipt.json)。未恢复该包的测试预测。

所有复制先核对已有文件；不同内容拒绝覆盖。ZIP、原始记录、源码快照和生成的审查报告均在被 Git 忽略的 `outputs/`，交接时需单独复制。

## 找回的代码

已从包内快照按原字节恢复 [coverage.py](../src/repro/selectors/coverage.py)、[选择器注册](../src/repro/selectors/__init__.py)及[训练反馈回放入口](../scripts/replay_failure_selection.py)，未覆盖快照中的根配置或依赖设置。

| evolution.selector | 类型覆盖 | 题面词集差异 |
|---|---|---|
| original | 原始有种子随机选择 | 原始有种子随机选择 |
| ablation | 启用 | 关闭 |
| lexical_only | 关闭 | 启用 |
| improved | 启用 | 启用 |

四策略历史运行入口是 [outputs/searchqa-dev-ablation-dec02/run.py](../outputs/searchqa-dev-ablation-dec02/run.py)。它复用旧四组、补跑另四组，仅评估 train/val；原执行命令保存在[原执行命令.md](../outputs/handoffs/member-b-searchqa-dev-ablation-partial-20261204/package/原执行命令.md)。历史绝对路径指向 B 的 HPC，不能直接当作本机路径。入口使用独占创建，保留拒绝重复写入的行为，本次没有执行它。

**lexical_only 的 condition 是 ablation，实际策略由 evolution.selector=lexical_only 区分。** 不按 condition 单独合并两种消融，也不改写历史配置。

快照由旧 HPC 源码加三个传输文件重建。运行计划中的两份 runner 哈希及前一计划哈希均匹配，当前恢复代码也与收到的快照一致；新增四组的 `source.json` 尚未收到，不能据此认定该快照已被逐运行来源验证。

## 已完成的核对

离线审查重算旧四组的 120 条验证预测，检查唯一 val ID、题面、参考答案、答案提取、EM/F1、选定技能和初始化技能哈希、模型指纹、调用数及 token 账本。旧四组训练反馈也与原始预测和事件回放一致。

另检查八份派生轨迹，共 48 批：其案例 ID 均属于冻结 train，参考答案和 F1 一致，四种选择规则能复现所声明的选择 ID，原父代回放 CSV 计数也一致。**新增四组的轨迹缺少原始预测与事件作支撑，这项自洽检查不证明实际模型输出、优化器提示或技能来源。**

| 种子 | 策略 | 报告答对数 | 当前证据 |
|---|---|---:|---|
| 1 | original | 21/30 | 原始验证逐题重算通过 |
| 1 | ablation | 23/30 | 原始验证逐题重算通过 |
| 1 | lexical_only | 22/30 | 摘要及派生轨迹自洽；原始记录缺失 |
| 1 | improved | 23/30 | 摘要及派生轨迹自洽；原始记录缺失 |
| 2 | original | 20/30 | 原始验证逐题重算通过 |
| 2 | ablation | 20/30 | 原始验证逐题重算通过 |
| 2 | lexical_only | 20/30 | 摘要及派生轨迹自洽；原始记录缺失 |
| 2 | improved | 22/30 | 摘要及派生轨迹自洽；原始记录缺失 |

seed 1 improved 声明的技能哈希与旧 ablation 相同，不能用旧预测代替它自己的验证。seed 2 improved 的完整技能哈希声明为 `b1185655e76e0d0677bffe6fc5721282bc5daf37e28328d555fb5228505a5165`，技能正文尚缺。

审查结果见[audit-results.json](../outputs/reports/searchqa-dev-ablation-recovery/20261204T071458196447Z-a1c969/audit-results.json)，其中包含旧四组正确题 ID 和仍缺的八个原始目录。保留相应材料后，可从仓库根目录无模型复核：

```bash
python outputs/reports/searchqa-dev-ablation-recovery/audit.py
```

脚本每次生成新报告，检查原始记录前后哈希不变。新原始目录到达时会明确停止，需先扩展审查范围再报告新结论。该脚本和原始材料同属 `outputs/` 交接内容。

## 仍需 B 从 HPC 取回

仓库原根为 `/hpc2hdd/home/wtao565/graphskill-b-1127/repo/`。以下四组均位于 `outputs/searchqa-dev-ablation-dec02/`，每组需完整的 evolution 和 validation 目录：

| 组 | evolution 下的运行目录 | validation 下的运行目录 |
|---|---|---|
| seed-1-lexical_only | 20261202T084617991617Z-0989ec | 20261202T090648983187Z-d9874b |
| seed-1-improved | 20261202T090823540018Z-73305f | 20261202T092520677110Z-e157e3 |
| seed-2-lexical_only | 20261202T092659317780Z-e02f72 | 20261202T095059034365Z-0fd2cd |
| seed-2-improved | 20261202T095204757041Z-e86495 | 20261202T101350332230Z-dd7bd9 |

需保留逐题预测、原始请求/响应、config、run_summary、data_manifest、model_identity、source、environment、calls、events、gpu，以及技能文件、history、operators 和 graphs。无需重跑来补造历史记录。

本次未调用模型、未改动数据或预算，1,150 题测试继续保持暂停。选择器、配置、集成和回放的 71 项测试通过，相关 Ruff 检查通过；合成离线测试仅证明接线和边界。
