# Gate 1 与 Representation Bridge 结果报告

- 日期：2026-12-13
- 工作目录：`D:\xuexi\yanjiusheng\非平稳\boundary_paper`
- 实验目录：`D:\xuexi\yanjiusheng\预印本复现\fuxian`
- 状态：Gate 1 完成；无界扫描未开启；Representation Bridge（唯一训练包）完成并停止

---

## 1. Gate 1：正式方差分解

输入：`data/derived/deep_seed_unit_effects.csv`  
方法：balanced-design Type II ANOVA sum-of-squares partition，按 model × horizon 分层。  
总 effect units：13,500。

| 成分 | 占 effect SS 的范围 |
|---|---:|
| DGP | 35.8%–76.1% |
| Initialization main effect | 0.01%–0.15% |
| DGP × initialization | 0.17%–1.79% |
| Replication within DGP | 13.4%–55.0% |
| Residual offset × replication | 4.8%–21.7% |

结论：

- initialization 的全局主效应很小；
- offset-linked residual variation 仍不可忽略；
- 现有 “seed variance share 5.8–26.8%” 是近似分解，已被正式 ANOVA 口径替代；
- 六个 deep effect 在五个 offset 下同号，86/90 个 DGP–model–horizon units 保持同号。

产物：

- `fuxian/scripts/analyze_formal_variance.py`
- `fuxian/output/formal_variance_20261212/deep_variance_partition.csv`
- `data/generated/deep_variance_partition_table.tex`

---

## 2. Gate 1：Author-prior 与 Validation-selected policy

设计：

- selection window：replications 0–14；
- evaluation window：replications 15–29；
- author-prior：author-matched set 内选最佳；无 author match 时选 `none`；
- validation-selected：全部十个 transform 中选最佳。

结果：

| Track | Author prior ΔMASE | Validation selected ΔMASE | Paired difference | Selected-better rate |
|---|---:|---:|---:|---:|
| Classical | -0.511 | -0.697 | -0.186 [-0.212, -0.160] | 39.0% |
| Deep | -1.608 | -1.848 | -0.241 [-0.283, -0.197] | 33.0% |

Negative paired difference favors validation selection.

解释：

- validation selection 降低平均误差；
- 改善在 cell–replication 层面高度异质，主要由少数大改善单元驱动；
- author prior 在 cell 层面仍然有竞争力；
- 该结果是 advantage in average error，不是 universal per-cell superiority。

产物：

- `fuxian/scripts/policy_comparison.py`
- `fuxian/output/policy_comparison_20261212/policy_summary.csv`
- `fuxian/output/policy_comparison_20261212/policy_paired_difference.csv`
- `data/generated/policy_summary_table.tex`
- `data/generated/policy_paired_table.tex`

---

## 3. Gate 1：M4 frequency contrast

设计：series-cluster bootstrap，diagnostic-clear matched/mismatched 对比。  
Gap = matched win rate minus mismatched win rate。

| Contrast | Matched-win difference | Gap difference | 95% cluster CI |
|---|---:|---:|---:|
| Hourly − Daily | 0.239 | 0.213 | [0.190, 0.236] |
| Hourly − Monthly | 0.214 | 0.253 | [0.228, 0.279] |

解释：

- frequency contrast 在描述性 series-cluster bootstrap 下排除零；
- 频率之间的系列组成、horizon 和样本量不同，不能写成 causal frequency effect；
- Daily kappa=0.098 仍意味着 Daily matched result 是 map-conditional。

产物：

- `fuxian/scripts/m4_frequency_contrast.py`
- `fuxian/output/m4_frequency_contrast_20261212/m4_frequency_contrasts.csv`
- `data/generated/m4_frequency_contrast_table.tex`

---

## 4. Stage 0 pilot

设置：

- 1 DGP（`linear_trend`）；
- transforms：`none`, `linear_detrend`；
- horizons：4, 24；
- reps：0, 1；
- 每个 arm 8 cells。

结果：

- Auto-ARIMA：8/8 ok；
- GRU+RevIN：8/8 ok；
- 总耗时约 8.9 s；
- 所有预测有限。

这满足进入 Stage 1 的工程条件。

---

## 5. Stage 1：Representation Bridge

设置：

- 4 DGPs：`linear_trend`, `random_walk`, `arfima_d40`, `multiplicative_variance`；
- 10 transforms；
- horizons：4, 12, 24；
- reps：0–14；
- 每个 arm 1,800 cells；总计 3,600 cells。

运行状态：

- Auto-ARIMA：1,800/1,800 ok；约 1,058.8 s；
- GRU+RevIN：1,800/1,800 ok；约 685.9 s；
- 无第二次扩展。

### 5.1 Bridge estimand

\[
\text{gap}=\overline{\Delta}_{\text{mismatched}}-\overline{\Delta}_{\text{matched}}
\]

\[
\text{attenuation}=\text{gap}_{\text{baseline}}-\text{gap}_{\text{bridge}}
\]

Median gap used as the bridge estimand because Auto-ARIMA h=4 has one extreme linear-trend MASE cell that dominates the mean.

### 5.2 Median attenuation

| Bridge | h=4 | h=12 | h=24 |
|---|---:|---:|---:|
| Auto-ARIMA | 0.078 | 0.036 | 0.104 |
| GRU+RevIN | 0.448 | 0.978 | 1.021 |

Interpretation：

- RevIN absorbs most of the matched gap across all three horizons on the bridge subset；
- Auto-ARIMA attenuates the gap modestly and consistently in median terms；
- the matched effect is representation-dependent, not fixed by the transform label；
- four-DGP cluster intervals are descriptive and wide; this is a targeted bridge, not a model ranking.

产物：

- `fuxian/scripts/representation_bridge.py`
- `fuxian/output/representation_bridge_pilot_20261213/bridge_cells.csv`
- `fuxian/output/representation_bridge_full_auto_arima_20261213/bridge_cells.csv`
- `fuxian/output/representation_bridge_full_revin_20261213/bridge_cells.csv`
- `fuxian/scripts/analyze_representation_bridge.py`
- `fuxian/output/representation_bridge_analysis_20261213/bridge_gap_summary.csv`
- `data/generated/bridge_gap_table.tex`

---

## 6. 论文中的新叙事

新主线：

1. matching 降低平均 harm，但不保证 uplift；
2. label source 与 selection uncertainty 改变结论；validation selection 有平均收益但非逐格优势；
3. initialization 的全局主效应很小，但 DGP×initialization 与 offset-linked residual 仍需报告；
4. representation 改变 boundary：RevIN 吸收大部分 matched gap，Auto-ARIMA 仅小幅衰减；
5. restoration 是独立 endpoint，Box–Cox boundary 是 parameterization-dependent；
6. M4 提供 frequency-specific external descriptive evidence。

没有写出：

- “原结果错误”；
- “RevIN 证明所有 transformation 无意义”；
- “Auto-ARIMA 失败”；
- “frequency 差异是 causal effect”；
- “4-DGP bridge 是完整 model zoo”。

---

## 7. 编译状态

- `main.pdf`：13 页；
- `supplement.pdf`：15 页；
- 无 LaTeX Error；
- 无 undefined reference；
- 无 Overfull/Underfull box；
- 摘要 250 words。

---

## 8. 停止条件

Representation Bridge 是唯一训练包，现已完成。  
不启动 DLinear/N-BEATS/PatchTST、区间预测、smearing/MSIS、Daily 加权或全 T/frequency 扫描。  
新的问题只进入 claim adjustment 或 future work。
