# 论文重定位决策（2026-12-14）

## 1. 最终定位

将论文从“另一个 classical preprocessing benchmark（经典预处理基准比较）”重定位为：

> **Selection-risk and restoration-aware audit of time-series preprocessing（时间序列预处理的选择风险与还原感知审计）。**

建议标题：

> **Mean-Improving but Cellwise Unreliable: A Selection-Risk and Restoration Audit of Time-Series Preprocessing**
>
> 中文释义：均值改善但逐格不可靠——时间序列预处理的选择风险与还原审计。

M4 不承担排行榜或规模竞速角色，只作为真实数据上的外部描述性审计语料（external descriptive audit corpus）。

## 2. 三条贡献

1. **Restoration-valid endpoint（还原有效终点）**：有限变换尺度预测不等于有效原始尺度预测；还原必须作为独立评价层。
2. **Selection risk / cellwise reliability（选择风险与逐格可靠性）**：validation selection 可以改善均值，但必须同时报告 win、harm、tie 和 better-than-prior。
3. **Candidate-set composition and label source（候选集组成与标签来源）**：author map 是理论先验；held-out map 与 cross-fitted reference 都不是 ground truth；候选集变化会改变 matched–mismatched estimand。

初始化与 RevIN/Auto-ARIMA 仅作为稳健性或机制探测，不进入三条主贡献。

## 3. 固定数字口径

### 3.1 Validation-selected policy

| Track | Win vs none | Harm vs none | Tie | Better than author prior |
|---|---:|---:|---:|---:|
| Classical | 50.12% | 33.95% | 15.93% | 39.0% |
| Deep | 66.96% | 28.59% | 4.44% | 33.0% |

解释口径：mean-improving but cellwise unreliable（均值改善但逐格不可靠）。不得把 harm 写成 50.1%/33.0%，不得写 majority-harming（多数有害）。

### 3.2 Candidate-set composition

- Classical mismatched − matched gap：0.384 [0.270, 0.458]。
- Exclude Box–Cox：0.299 [0.178, 0.380]。
- Exclude log/Box–Cox family：0.088 [-0.049, 0.181]。

### 3.3 Restoration

- Deep grid：32,395 个 primary successes；23 个 primary 通过后仍 restoration failure；32,372 个 restoration-valid successes。
- Synthetic unrestricted Box–Cox：classical 10/8,100；deep 6/3,240。
- Bounded Box–Cox：classical 3/8,100；deep 3/3,240。
- Yeo–Johnson、asinh：两组均 0 failure。
- M4 Box–Cox primary success：85.17%；restoration-valid success：79.38%。
- M4 Box–Cox 在通过 primary endpoint 的 cells 中仍有 6.80% restoration failure（3,370/49,571）。
- 全 M4 cells 中对应比例约 0.58%（3,370/582,000），不得混写。

### 3.4 Initialization and bridge

- Balanced ANOVA：initialization main 0.01%–0.15%；DGP × initialization 0.17%–1.79%；residual 4.8%–21.7%。
- RevIN median attenuation：0.448 / 0.978 / 1.021；三个 4-DGP cluster CI 均含零。
- Auto-ARIMA median attenuation：0.078 / 0.036 / 0.104。
- RevIN 只作为 secondary directional probe（次要方向性探测），不作为普遍架构结论。

## 4. 文献区分

### Salles et al. 2019

- 已在非平稳变换方法实验中比较方法，并说明 validation phase 可帮助选择变换。
- 本文不声称首次使用 validation，也不把“选择合适变换可改善预测”作为新贡献。
- 本文区别：matched vs mismatched 的 harm avoidance、逐格选择风险、候选集组成、label source 和 restoration-valid endpoint。

### Padilha et al. 2026

- 已研究 11 个模型 × 16 条可逆预处理管线 × 约 29,000 条 M4 序列，提出 structural preprocessing bias，并报告 per-series optimization potential 约 27%–87%。
- 本文不声称首次发现 preprocessing bias，不声称首次进行大规模 M4 preprocessing benchmark，不以 PatchTST、RevIN 或模型数量作为新颖性。
- 本文区别：检验潜在收益在独立 validation、逐格 harm、候选集变化和 restoration validity 下是否仍然可用。

## 5. 禁止 claim

- 首次 preprocessing benchmark（首次预处理基准）。
- 首次用 validation 选择变换（首次通过验证集选择变换）。
- majority-harming（多数有害）。
- Nearly Unbiased（近乎无偏）。
- restoration safety is free（还原安全无代价）。
- 6.80% of all M4 cells（全部 M4 格中 6.80%）。
- cross-fitted benchmark is a true oracle（交叉拟合基准是真 oracle）。
- RevIN universally absorbs preprocessing benefit（RevIN 普遍吸收预处理收益）。
- complete boundary theory（完整边界理论）。

## 6. 写作与验证约束

- 主文结果顺序：restoration-valid endpoint → selection risk → candidate composition / label source → M4 external descriptive audit。
- RevIN bridge 移入补充材料，主文最多保留一处次级解释。
- 不新增模型、不扩大 limitation、不检查哈希文件。
- 验证：LaTeX 编译、未定义引用、版面警告、摘要词数、关键数字对账、禁用短语扫描、主文与补充材料 PDF 生成。
