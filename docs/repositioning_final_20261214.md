# 论文重定位最终报告（2026-12-14）

- 工作目录：`D:\xuexi\yanjiusheng\非平稳\boundary_paper`
- 状态：本轮 bounded writing/repositioning package（有界写作与重定位包）已完成
- 实验状态：未训练新模型，未开启第三个实验包
- 最终定位：**Selection-risk and restoration-valid audit of time-series preprocessing（时间序列预处理的选择风险与还原有效审计）**

---

## 1. 最终交付

- 主文：`main.pdf`，11 页
- 补充材料：`supplement.pdf`，17 页
- 定位决策：`reports/repositioning_decision_20261214.md`
- 主标题：

> **Mean-Improving but Cellwise Unreliable: A Selection-Risk and Restoration Audit of Time-Series Preprocessing**
>
> 中文释义：均值改善但逐格不可靠——时间序列预处理的选择风险与还原审计。

---

## 2. 完成的叙事调整

### 2.1 三条贡献的顺序

1. **Restoration-valid endpoint（还原有效终点）**  
   有限变换尺度预测与有效原始尺度预测被明确区分；deep grid 中 23 个 conventional-endpoint（常规终点）通过格仍发生 restoration failure（还原失败）。
2. **Selection risk / cellwise reliability（选择风险与逐格可靠性）**  
   validation-selected policy（验证集选择策略）由均值叙事改为 win/harm/tie/better-than-prior（胜/害/平及优于先验）联合叙事。
3. **Candidate-set composition and label source（候选集组成与标签来源）**  
   author map 是理论先验；held-out map 与 cross-fitted reference 都不是 ground truth；候选集变动会改变 matched–mismatched estimand（匹配—错配目标量）。

### 2.2 结果结构

主文 Results 已重排为：

1. Restoration defines a separate valid endpoint（还原定义独立有效终点）
2. Mean improvement coexists with cellwise harm（均值改善与逐格伤害并存）
3. Candidate composition and label source change the estimand（候选集与标签来源改变目标量）
4. M4 provides an external restoration and selection check（M4 作为外部还原与选择检查）

RevIN 仅保留为讨论中的次级方向性解释，完整桥接结果位于补充材料。

---

## 3. 文献定位

已加入并引用：

- Salles et al. 2019，*Nonstationary time series transformation methods: An experimental review*，Knowledge-Based Systems，DOI `10.1016/j.knosys.2018.10.041`。
- Padilha et al. 2026，*Are We Really Benchmarking Forecasting Models? The Impact of Preprocessing on Time Series Performance*，arXiv `2610.09096v2`。

论文已明确说明：

- 不声称首次使用 validation 选择变换；
- 不声称首次发现 preprocessing bias；
- 不与 Padilha 的大规模 M4 benchmark 争规模或模型数量；
- 本文区别是逐格选择风险、候选集组成、标签来源和 restoration-valid endpoint。

Related Work 对照表位于主文 Table 1。

---

## 4. 关键数字对账

### 4.1 Validation-selected policy

| Track | Win vs none | Harm vs none | Tie | Better than author prior |
|---|---:|---:|---:|---:|
| Classical | 50.12% | 33.95% | 15.93% | 39.0% |
| Deep | 66.96% | 28.59% | 4.44% | 33.0% |

已生成：

- `data/derived/policy_reliability.csv`
- `data/generated/policy_reliability_table.tex`

来源：既有 archived replication logs（归档复制日志）经 `policy_comparison.py` 的只读派生计算；没有新增训练。

### 4.2 Candidate-set composition

- Primary gap：0.384 [0.270, 0.458]
- Exclude Box–Cox：0.299 [0.178, 0.380]
- Exclude log/Box–Cox family：0.088 [-0.049, 0.181]

### 4.3 Restoration

- Deep grid restoration-valid endpoint：32,372/32,400
- Restoration-only failures：23
- Unrestricted Box–Cox：classical 10/8,100；deep 6/3,240
- Bounded Box–Cox：3/8,100；3/3,240
- Yeo–Johnson、asinh：0/8,100；0/3,240
- M4 Box–Cox primary success：85.17%
- M4 Box–Cox restoration-valid success：79.38%
- Conditional failure among primary successes：6.80%（3,370/49,571）
- Full-corpus share：0.58%（3,370/582,000）

说明：任务说明中的约 0.59% 为近似值；按现有 `classic_cells.csv` 的原始 cell 计数为 0.5790%，正文采用 0.58%，避免混淆条件比例与全语料比例。

已生成：

- `data/derived/m4_restoration_endpoint.csv`
- `data/generated/m4_restoration_endpoint_table.tex`

### 4.4 RevIN bridge

- Median attenuation：0.448 / 0.978 / 1.021
- Auto-ARIMA：0.078 / 0.036 / 0.104
- 三个 RevIN 4-DGP cluster CI 均包含零
- 仅作为 secondary directional probe（次要方向性探测）

---

## 5. 编译与自动检查

### 主文

- `main.pdf`：11 页
- LaTeX Error：无
- Undefined reference：无
- Undefined citation：无
- Overfull/Underfull box：无
- 摘要词数：238

### 补充材料

- `supplement.pdf`：17 页
- LaTeX Error：无
- Undefined reference：无
- Overfull/Underfull box：无

### 摘要前五句

1. 平均收益评价不足；
2. validation / cross-fitted / restoration 设计；
3. mean improvement 与 cellwise harm；
4. restoration-valid endpoint；
5. 贡献边界。

### 禁用表述扫描

以下表述均未出现：

- `majority-harming`
- `Nearly Unbiased`
- `6.80% of all M4`
- `oracle realization ratio`
- `restoration safety is free`
- `first preprocessing benchmark`
- `RevIN universally`
- `complete boundary theory`

---

## 6. 修改文件

### 论文文件

- `main.tex`
- `titlepage.tex`
- `paper_sections/abstract_revised.tex`
- `body.tex`
- `paper_sections/study2_m4_results.tex`
- `supplement.tex`
- `references.bib`

### 生成表与派生数据

- `data/generated/policy_reliability_table.tex`
- `data/generated/m4_restoration_endpoint_table.tex`
- `data/derived/policy_reliability.csv`
- `data/derived/m4_restoration_endpoint.csv`

### 既有分析脚本的最小更新

- `D:\xuexi\yanjiusheng\预印本复现\fuxian\scripts\policy_comparison.py`

更新内容仅为输出 policy reliability（策略可靠性）所需的 win/harm/tie 统计和表格，不改变训练数据或模型结果。

---

## 7. 结论

本轮已把论文从“条件边界 / M4 因子审计”重构为：

> **甄别平均收益能否在独立选择、候选集变化和还原条件下成立的选择风险审计。**

成功标准已满足：Salles/Padilha 已引用并区分，Restoration 成为第一贡献，Selection risk 使用逐格分布，Candidate composition 与 label source 进入核心叙事，RevIN 降为次级材料，主文与补充材料均编译通过。按停止规则，本轮完成后停止，不自动开启新实验。
