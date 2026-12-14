# Mean-Improving but Cellwise Unreliable

**A Selection-Risk and Restoration Audit of Time-Series Preprocessing**

本仓库包含论文 LaTeX 源文件、实验代码、复制实验原始日志、论文表格生成所需的派生数据，以及最终审计报告。论文编译生成的 `main.pdf` 和 `supplement.pdf` 不纳入版本控制。

## 研究定位

论文研究时间序列预处理中的两个独立问题：

1. **Selection risk（选择风险）**：validation selection 可以改善平均预测误差，但平均改善不等于逐格可靠。
2. **Restoration-valid endpoint（还原有效终点）**：有限变换尺度预测不等于有效的原始尺度预测。

M4 在论文中作为外部描述性审计语料，不用于构建排行榜或宣称官方 M4 测试结果。

## 仓库结构

```text
.
├── manuscript/                     # 可独立编译的 LaTeX 工程
│   ├── main.tex                    # 主文入口
│   ├── supplement.tex              # 补充材料入口
│   ├── body.tex
│   ├── titlepage.tex
│   ├── references.bib
│   ├── paper_sections/             # 摘要与 M4 正文片段
│   └── data/generated/             # 论文编译所需 TeX 表格
│
├── code/                           # 实验与结果复算代码
│   ├── src/                        # DGP、变换、模型与生产运行模块
│   ├── scripts/                    # classic/deep 复算、policy、variance、bridge 分析
│   ├── deep/                       # MLP/GRU runner、并行调度、分析与预注册文件
│   ├── m4/                         # M4 数据准备、rolling-origin runner 与聚类推断
│   ├── env/                        # Python/依赖版本及 BLAS 信息
│   ├── docs/                       # 原始复现协议、偏离记录与数字来源表
│   └── requirements.txt
│
├── data/                           # 论文证据数据
│   ├── classic/raw/                # 经典模型 30 组 replication 日志
│   ├── classic/derived/            # 经典轨派生结果
│   ├── deep/raw/                   # MLP/GRU 30 组 replication 日志
│   ├── deep/analysis/              # cell-summary、主效应及模型比较
│   ├── audit/                      # round-trip 与完整性审计
│   ├── real/derived/               # M4 派生结果及压缩的 classic_cells.csv.gz
│   └── derived/                    # 论文数值对账用汇总结果
│
├── supporting-data/                # 轻量审计数据镜像
│   ├── derived/
│   └── m4/
│
├── reproduced-output/              # 已保存的结果复算输出
│   └── representation_bridge/      # Auto-ARIMA/RevIN 桥接单元结果
│
├── docs/                           # 最终报告、证据映射与审稿问题记录
├── Makefile
├── .gitignore
└── README.md
```

## 论文编译

环境要求：TeX Live 或兼容发行版，包含 `latexmk`、BibTeX 和常用 LaTeX 宏包。

```bash
cd manuscript
latexmk -pdf main.tex
latexmk -pdf supplement.tex
```

也可以在仓库根目录运行：

```bash
make all
```

生成的 PDF 会被 `.gitignore` 排除。

## Python 环境

核心环境为 Python 3.12。基础依赖见：

- `code/requirements.txt`
- `code/env/env_lock.txt`
- `code/env/blas_info.txt`

安装示例：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r code/requirements.txt
```

深度模型实验还需要安装与平台匹配的 PyTorch。正式实验使用 `PyTorch 2.11.0+cu128`，具体执行环境与偏离记录见：

- `code/deep/PREREGISTRATION.md`
- `code/deep/DEVIATIONS.md`

## 代码入口

### 经典轨与深度轨

- `code/src/dgp_balanced.py`：18 个数据生成过程
- `code/src/transformations_fixed.py`：变换与逆变换实现
- `code/src/production_run.py`：经典模型生产运行模块
- `code/scripts/repro_runner.py`：可配置 replication 的复现 runner
- `code/deep/deep_runner.py`：MLP/GRU direct multi-horizon runner
- `code/deep/deep_parallel.py`：按 DGP × model 分片并行调度
- `code/deep/deep_analyze.py`：深度轨效应与置信区间分析

运行这些模块时建议将公共模块加入 Python 路径：

```powershell
$env:PYTHONPATH = "code/src"
```

### 论文结果复算

- `code/scripts/wp1_author_facing_sensitivity.py`：候选集组成敏感性
- `code/scripts/wp8_label_audit.py`：held-out label audit、bootstrap 与 cross-fit
- `code/scripts/policy_comparison.py`：author prior 与 validation-selected policy
- `code/scripts/analyze_formal_variance.py`：balanced-design variance partition
- `code/scripts/m4_frequency_contrast.py`：M4 series-cluster frequency contrast
- `code/scripts/analyze_representation_bridge.py`：Auto-ARIMA/RevIN 桥接分析

### M4

- `code/m4/prepare_m4.py`：M4 样本与 rolling-origin 窗口准备
- `code/m4/run_classic_full.py`：M4 主网格运行
- `code/m4/audit_classic_full.py`：完整性与失败格审计
- `code/m4/wp4_m4_cluster_smape.py`：series-cluster 推断与 sMAPE 检查
- `code/m4/wp4_stability_benefit.py`：诊断稳定性与匹配收益的探索性关联

M4 原始 TSF 文件体积较大，未纳入本仓库。仓库提供经过筛选和汇总的 M4 派生结果；完整 M4 表保存在 `data/real/derived/classic_cells.csv.gz`。

## 数据说明

- `data/classic/raw/` 与 `data/deep/raw/` 保存论文使用的 30 组 replication 原始日志。
- `data/deep/analysis/cell_summary.csv` 是 label audit 与 policy comparison 所需的逐格汇总。
- `data/audit/` 保存 round-trip 审计和完整性检查结果。
- `data/real/derived/classic_cells.csv.gz` 是 M4 主网格的压缩单元格表。
- `manuscript/data/generated/` 是唯一被 LaTeX 编译直接引用的表格目录。

## 可复现性说明

代码来自实际实验工作区，保留了实验阶段的脚本、预注册文件和偏离记录。部分脚本中的默认路径仍指向原始工作区，因此跨机器运行时应：

1. 使用脚本提供的 `--paper-root`、`--raw`、`--out` 等参数显式指定本仓库路径；
2. 将 `code/src` 加入 `PYTHONPATH`；
3. 将复算输出写入 `reproduced-output/`；
4. 若重新生成论文表格，将结果同步到 `manuscript/data/generated/`。

## 主要报告

- `docs/repositioning_decision_20261214.md`
- `docs/repositioning_final_20261214.md`
- `docs/claim_evidence_map.md`
- `docs/gate1_gate2_results_20261213.md`
- `docs/final_results_summary_20261211.md`

## 版本控制约定

以下内容不纳入仓库：

- `*.pdf`
- LaTeX 构建中间文件
- `cache/`
- Python 缓存
- 模型检查点与临时日志
- 大型 M4 原始 TSF 文件

论文最终 PDF 请在本地编译生成。
