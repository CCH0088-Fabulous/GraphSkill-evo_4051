# GraphSkillEvo · 代码审查版

本分支对应 AIAA 4051 六页报告。核心问题是：每次只允许给优化器三条训练失败时，覆盖不同错误类型和问题措辞，能否改善冻结技能的问答准确率？可以先在 CPU 上复算论文结果，再沿下面四个入口读实现。

## 现场复算表 4 和表 5

在仓库根目录使用 Python 3.11 或更新版本。下列步骤只读随仓库提供的数据。核心审查不需要 GPU、模型权重、原始运行目录或上游源码。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/review_report.py
python -m pytest -q tests/test_selectors.py tests/test_same_environment_audit.py
```

测试用于核对选择器行为和统计审计，可结合对应实现与实验产物一起阅读。

两个种子都使用同一批 50 题。表 4 应读出 original 和 combined 的平均 EM 为 **68% 和 66%**，按题配对差 **−2 pp**（95% 区间 −7 到 +3）。表 5 的测试输出 token 为 **8,450 和 13,495**。旧 A30 的 MIG 模式和设备映射等字段未保存。复算从已发布的逐题得分开始，原始响应的提取与评分见下表。

## 离线 smoke 和全量测试

在上面的虚拟环境中，按顺序执行。第一组命令恢复锁定的源码并安装其运行依赖，可以运行使用合成问答的 smoke。第二组补齐全量 CPU 测试需要的 PyArrow、FastAPI 和 PyTorch。两组都无需模型权重。

```bash
python scripts/fetch_sources.py
python -m pip install -e ./third_party/GraphSkillEvo
python -m repro smoke --dataset searchqa

python -m pip install -e '.[data,dev]' fastapi torch
python -m pip check
python -m pytest -q
```

## 面试阅读顺序

| 审查问题 | 从哪段代码开始 | 可当场核对的证据 |
|---|---|---|
| 一次更新用哪些数据？ | [进化入口](src/repro/integration/graphskillevo.py)、[父代与后代](src/repro/integration/bounded_trainer.py) | [SearchQA 各轮谱系](outputs/reproduction/summary/searchqa/graphs/seed-0-lineage.mmd) |
| 三条失败怎样选？ | [固定种子的随机抽样](src/repro/selectors/original.py)、[覆盖与 Jaccard](src/repro/selectors/coverage.py) | [四策略差异测试](tests/test_selectors.py)、[同父代的真实变异](outputs/exploration/summary/mechanism-analysis/README.md) |
| 为什么答对实体还能丢分？ | [回答提取与 EM/F1](src/repro/evaluation/metrics.py) | [开发失败案例](outputs/reproduction/summary/development-failure-analysis/analysis.md) |
| 如何从 50 题得到均值、区间和成本？ | [paired_summary](src/repro/evaluation/same_environment.py)、[请求计量](src/repro/inference/accounting.py) | [A30 主表、逐题记录和账本](outputs/exploration/summary/same-environment/README.md) |

本分支保留真实的训练、验证、冻结测试入口、四种选择策略以及已发布的实验材料。一次性开发归档审计、旧四策略评测批次脚本、历史汇总生成器和单题演示可在[完整实验版本](https://github.com/CCH0088-Fabulous/GraphSkill-evo_4051/tree/4aaeeb0786978d65ee50d288f38940594d8f7d21)查看。下方为需要实际运行模型时的配置与复现步骤。

从仓库根目录运行 `python outputs/exploration/summary/mechanism-analysis/generate.py` 可重建三个机制案例。先按上节安装锁定源码，将八组 SearchQA 开发原件放回 `outputs/exploration/` 下的原运行路径，并备好 `searchqa.course` 指定的数据目录。数据另存时加 `--data-root /实际路径/searchqa`。脚本只读训练、验证数据和开发记录，写入独立的新报告目录。

两个分析目录中的生成器和复算指引随审查版维护。历史清单记录的是发布当时的字节，核对其中的生成器或说明文件时，请使用[对应的归档版本](https://github.com/CCH0088-Fabulous/GraphSkill-evo_4051/tree/4aaeeb0786978d65ee50d288f38940594d8f7d21/outputs)。

## Linux 安装

先准备 Conda、Git、NVIDIA 驱动及 CUDA 12.8 编译工具，详见 [系统准备](docs/environment.md#系统准备)。在仓库根目录依次执行：

```bash
conda create -n graphskill python=3.12 pip -y
conda activate graphskill
python -m pip install --upgrade pip
python -m pip install -c requirements/lock.linux.txt setuptools wheel packaging ninja
python -m pip install -c requirements/lock.linux.txt torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r requirements.txt
python scripts/fetch_sources.py
python -m pip check
```

`requirements.txt` 使用 Linux 依赖锁，上游包从 GitHub 的锁定提交安装，无需预先存在本地 `third_party/GraphSkillEvo`。随后 `fetch_sources.py` 恢复同版源码，供实验读取固定 ID、初始技能及校验来源。CUDA 扩展需先安装 PyTorch，并使用上面的 `--no-build-isolation`；安装不会下载模型权重。环境名可自行更换。

## 模型与数据设置

所有入口继承根 [config.yaml](config.yaml)。先按下表准备文件；相对路径均以**仓库根目录**为基准，换机器时只在该文件调整对应路径。

| 用途 | `config.yaml` 配置项 | 设置为 |
|---|---|---|
| 完整 Qwen3.5-9B 模型 | `model.local_path` | 你本机完整模型目录的绝对路径 |
| SearchQA 正式数据 | `presets.searchqa.course.data.split_dir` | `data/processed/searchqa` |
| HotpotQA 当前正式数据 | `presets.hotpotqa.provisional.data.split_dir` | `data/processed/hotpotqa-stratified-v2` |
| 两个小实验数据 | `presets.<数据集>.pilot.data.split_dir` | `data/pilot/searchqa`、`data/pilot/hotpotqa` |
| HotpotQA 历史 pilot 来源 | `presets.hotpotqa.course.data.split_dir` | `data/processed/hotpotqa` |

模型通过 Transformers 加载。修改 `model.local_path` 指向含配置、tokenizer、权重索引及全部分片的完整目录；仓库 `models/` 的早期非权重缓存不完整。**非空的 `.env` / 环境变量 `REPRO_MODEL_PATH` 会覆盖 YAML**；想使用 YAML 时将其清空。

数据不随 Git 提供：向 A 复制完整的 `data/processed/` 和 `data/pilot/`，保留各目录的 `train.jsonl`、`val.jsonl`、`test.jsonl`、`split_manifest.json`，并与仓库 `manifests/` 配套。`preparation.raw_cache_dir=data/raw` 仅是原始数据缓存，不能用作 `split_dir`。移动目录只改相应 `split_dir`，不改固定 ID、来源或清单。

缺少 pilot 时，先取得两个 `*.course` 目录（HotpotQA 为历史 `data/processed/hotpotqa`），再运行 `python scripts/make_pilot_data.py`；它只从既有 train/val 生成 10/5/0，不重抽正式数据。详细准备步骤见 [环境说明](docs/environment.md#数据准备与路径检查)。

## 结果目录

结果集中在 [outputs/](outputs/README.md) 下的两个目录。

- [基础复现](outputs/reproduction/README.md)保存 A 的正式复现与审计，默认写入位置为 `outputs/reproduction`。
- [初步探索](outputs/exploration/README.md)保存 B 的比较、消融和额外面板，使用 `exploration` 预设写入 `outputs/exploration`。

两组的 `summary/` 随 Git 提供汇总 CSV、审计摘要、开发技能图和来源索引，可直接开始分析。完整运行记录按组另外交接。新增冻结测试及[统一研究结果和成本](outputs/exploration/summary/research-summary/report.md)保留负结果、相同技能和环境差异。

## 测试结果

EM/F1 为三个种子的百分比均值 ± 样本标准差。各数据集重复使用同一份固定测试题，不增加独立题数。

| 数据集 | 条件 | EM | F1 |
|---|---|---:|---:|
| SearchQA | 无技能 | 64.67 ± 1.15 | 71.88 ± 1.53 |
| SearchQA | 初始技能 | 62.67 ± 1.15 | 70.63 ± 0.99 |
| SearchQA | 原方法选定技能 | 63.33 ± 1.15 | 69.73 ± 0.70 |
| HotpotQA | 无技能 | 63.40 ± 0.82 | 78.24 ± 0.66 |
| HotpotQA | 初始技能 | 60.93 ± 0.15 | 74.93 ± 0.44 |
| HotpotQA | 原方法选定技能 | 63.43 ± 0.25 | 77.53 ± 0.23 |

本轮没有显示原方法稳定优于无技能。延迟、成本、技能演化及原始证据见 [成员 A 报告与演示稿](docs/member-a-report.md)。

冻结测试入口 `--test-from-batch` 要求同一数据集按顺序完成种子 `0 42 127` 的全部验证，开发期间未向模型发送测试题。批次要求与续跑命令见[冻结测试说明](docs/reproduction-plan.md#冻结测试与续跑)。

## B C 独立复现验收

B、C 完成上述安装和路径设置后，各自从仓库根目录执行一次；单 GPU 上依次运行。

```bash
conda activate graphskill
python -m pip check
python -m repro show-config --config configs/searchqa.pilot.yaml
python -m repro doctor --config configs/searchqa.pilot.yaml
python -m repro validate-data --config configs/searchqa.pilot.yaml
python -m repro validate-data --config configs/hotpotqa.pilot.yaml
python scripts/run_pilots.py --set evolution.generations=2
```

pilot 使用两个真实数据集各 10 train / 5 val / 0 test，自动管理模型服务，完成八个子运行；它是流程验收，不是研究成绩。无需预先手动启动服务。

保留打印的 `outputs/reproduction/pilot-check/<batch>/`。分别对两个 `runs/<dataset>/selected_val/<run>/` 执行：

```bash
python -m repro summarize --run "本次 selected_val 子运行的实际目录"
```

通过条件：批次及八个子运行完成；两次进化各两轮；两个独立验证各有 5 条唯一 val 预测；调用账本、技能与原始输出可追溯；没有测试预测、pending 或未知用量。成员填写 [验收记录](docs/reproduction-acceptance.md)，A 复核。B、C 已各自完成双数据集 pilot。历史批次 ID 和 A 的复核状态见验收记录。

无模型时可先运行 `python -m repro smoke --dataset searchqa`；它仅检查 synthetic 离线接线，不替代真实 pilot 验收。

## 文档入口

- [后续工作与课程交付](NEXT_STEPS.md)：取回材料后的验收顺序、分工及 PDF 要求对照。
- [成员 A 初稿与演示](docs/member-a-report.md)：设置、实现、结果、限制、技能图及演示讲稿。
- [Linux 配置指南](docs/environment.md)：系统依赖、环境安装、模型与数据准备、服务管理及排错。
- [实验与交接](docs/reproduction-plan.md)：正式入口、当前批次、B/C 分工及固定证据。
- [配置](docs/configuration.md)、[实验协议](docs/experiment-protocol.md)、[模块职责](docs/architecture.md)。
- [课程要求](nlp-project5.pdf)、[小组分工](group_div.md)、[HotpotQA 划分说明](hotpot_split.md)。

HotpotQA 的 v2 数据已固定为 300/150/1000。新运行核验修订后的说明，并保留抽样时的说明哈希，细节见[协议版本说明](docs/configuration.md#hotpotqa-说明版本)。完整数据、模型和原始运行记录按需另外交接。
