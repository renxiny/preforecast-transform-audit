# Claim–Evidence Map

本文件把主文中的关键主张映射到具体数据文件、派生表和审计结果。状态分为三类：

- **Primary-supported**：冻结设计中直接支持的数值结果。
- **Conditional/descriptive**：只在特定 DGP、模型、horizon、restoration 规则或作者地图下成立。
- **Not claimed**：本论文没有直接检验或没有足够证据的主张。

## 1. 设计规模与失败格

| 主张 | 证据 | 状态 |
|---|---|---|
| 经典轨道为 18 DGPs × 10 transformations × 5 models × 3 horizons × 30 reps = 81,000 cells | `data/classic/raw/meta.json`；30 个 replication 文件；`data/derived/claim_summary.json` | Primary-supported |
| 经典轨道 80,989 个成功、11 个失败 | `data/classic/derived/summary.json`；`data/classic/derived/failure_cells.csv` | Primary-supported |
| 深度轨道为 18 DGPs × 10 transformations × 2 models × 3 horizons × 30 reps = 32,400 cells | `data/deep/raw/`；`data/deep/analysis/summary.json`；`data/derived/claim_summary.json` | Primary-supported |
| 深度轨道 32,395 个 primary success、5 个 primary failure | `data/deep/analysis/summary.json`；`data/deep/analysis/failure_summary.csv`；`data/derived/restoration_summary.json` | Primary-supported |
| 5 个 deep primary failures 全部为 Box--Cox 逆变换后的非有限值 | `data/deep/analysis/failure_summary.csv`；`data/derived/restoration_summary.json` | Primary-supported |

## 2. Matched versus none

| 主张 | 证据 | 状态 |
|---|---|---|
| 经典 matched transformation 相对 none 的 win rate 为 51.75% [50.59, 52.84] | `data/classic/derived/summary.json`；`data/derived/claim_summary.json`；`data/generated/classic_primary_table.tex` | Primary-supported |
| 经典 matched transformation 的 mean MASE 为 1.791 [1.695, 1.921] | 同上 | Primary-supported |
| 经典 matched transformation 仍有 47.99% 的 cell 严格变差 | `data/derived/claim_summary.json`；`data/derived/classic_endpoint_per_replication.csv` | Conditional/descriptive |
| 深度 matched transformation 的 win rate 为 63.77%，harm rate 为 36.23% | `data/deep/raw/`；`data/derived/claim_summary.json`；`figures/fig_harm_uplift.pdf` | Primary-supported |
| 六个 deep primary effects 全部为正，范围 0.775–2.386 | `data/deep/analysis/primary_effects.csv`；`data/generated/deep_primary_table.tex` | Primary-supported |
| Matched transformation 在多数 cell 中并不保证 uplift | 经典与深度 win/harm rates；`figures/fig_harm_uplift.pdf` | Conditional/descriptive |

## 3. Mismatched versus none

| 主张 | 证据 | 状态 |
|---|---|---|
| 经典 full-set mismatched win rate（含 identity）为 33.94% [33.43, 34.46] | `data/classic/derived/summary.json`；`data/derived/claim_summary.json` | Sensitivity definition |
| 经典 author-facing mismatched win rate（排除 identity）为 38.37% [37.78, 38.95] | 同上 | Primary-supported |
| 经典 mismatched mean MASE（排除 identity）为 2.175 [2.119, 2.235] | 同上 | Primary-supported |
| 经典 mismatched-minus-matched MASE gap（排除 identity）为 0.384 [0.270, 0.458] | `classic_endpoint_per_replication.csv`；`classic_gap_sensitivity_author_facing.csv` | Primary-supported |
| Deep 15-DGP mismatched win rate 为 39.42%，harm rate 为 48.67% | `data/deep/raw/`；`data/derived/claim_summary.json`；`figures/fig_harm_uplift.pdf` | Conditional/descriptive |
| 错配变换比匹配变换更常造成伤害，但并非每个 cell 都伤害 | 经典与深度 win/harm rates；`data/derived/claim_summary.json` | Conditional/descriptive |
| 所有 matched transformations 都优于所有 mismatched transformations | 三个 deep unit reversals；ARIMA horizon-4 reversal | Not claimed |

## 4. Author map versus held-out labels

| 主张 | 证据 | 状态 |
|---|---|---|
| Author map 与 held-out map 在经典 18 DGPs 中一致 7 个 | `data/derived/heldout_label_map_classic.csv`；`data/derived/claim_summary.json` | Conditional/descriptive |
| Author map 与 held-out map 在 deep 15 DGPs 中一致 7 个 | `data/derived/heldout_label_map_deep.csv`；`data/derived/claim_summary.json` | Conditional/descriptive |
| 经典 held-out selected transformations 的 mean ΔMASE 为 -0.697 [−0.728, −0.666]，win rate 50.1% | `data/derived/claim_summary.json`；`data/generated/label_agreement_table.tex` | Conditional/descriptive |
| Deep held-out selected transformations 的 mean ΔMASE 为 -1.848 [−1.980, −1.718]，win rate 67.0% | 同上 | Conditional/descriptive |
| Author map 是 objective ground truth | 无独立验证；map 是作者先验 | Not claimed |
| 数据驱动 map 是 ground truth | 选择依赖 validation-period error，属于 oracle-assisted descriptive benchmark | Not claimed |

## 5. Model, horizon, and DGP heterogeneity

| 主张 | 证据 | 状态 |
|---|---|---|
| 经典 15 个 model–horizon 组合中 14 个 mean gap 为正，ARIMA h=4 为 −0.441 | `data/derived/classic_model_horizon_effects.csv` | Conditional/descriptive |
| Deep 六效应全部为正，但 3 个 DGP–horizon–model unit 反向 | `data/derived/deep_unit_effects.csv`；`data/generated/deep_unit_table.tex` | Primary-supported（聚合）/Conditional（unit） |
| 三个反向 unit：GRU h4 deterministic_seasonal −0.030；GRU h24 quadratic_trend −3.786；MLP h24 quadratic_trend −0.948 | `data/derived/deep_unit_effects.csv` | Conditional/descriptive |
| 所有 DGP 的 deep mean effect 均为正 | `data/derived/deep_dgp_contributions.csv` | Conditional/descriptive |
| Aggregate effect 不是由单一 DGP 完全驱动 | 15 个 DGP mean 均正；top 3 positive mass share 59.9% | Conditional/descriptive |
| Deep aggregate effect 等于每个 DGP、每个 model、每个 horizon 的相同效应 | 存在 unit reversals 和 DGP concentration | Not claimed |

## 6. DGP contribution and extremes

| 主张 | 证据 | 状态 |
|---|---|---|
| Top 3 DGP contributions 为 trend_seasonal 4.191、trend_break 4.093、random_walk_drift 3.309 | `data/derived/deep_dgp_contributions.csv` | Conditional/descriptive |
| Top 3 占 positive DGP mass 的 59.9% | 同上；`data/derived/claim_summary.json` | Conditional/descriptive |
| 最大 successful deep MASE 为 92.032 | `data/derived/claim_summary.json`；`data/derived/extreme_cells_top10.csv` | Primary-supported |
| 1,542 个 successful cells 的 MASE > 10；15 个 > 50 | 同上 | Primary-supported |
| 极端值可以删除而不影响结论 | Winsorized/median 结果改变幅度；primary 不删除极值 | Not claimed |

## 7. Restoration validity

| 主张 | 证据 | 状态 |
|---|---|---|
| 24 条 non-finite round-trip audit records | `data/audit/roundtrip_audit_rows.csv`；`data/audit/roundtrip_audit_summary.json`；`data/derived/restoration_summary.json` | Primary-supported |
| 23 条 primary success 但 restoration audit 失败 | 同上 | Primary-supported |
| 1 条同时为 primary failure | 同上 | Primary-supported |
| Composite restoration-valid success 为 32,372 / 32,400，composite failure 为 28 | 同上；`data/generated/restoration_table.tex` | Primary-supported |
| Restoration anomalies 集中于 stationary_ar2 rep18（16 cells）和 near_unit_root_99 rep20（8 cells） | `data/audit/roundtrip_audit_summary.json`；`data/derived/restoration_summary.json` | Primary-supported |
| 24 个 audit anomalies 等于 24 个 training failures | 5 primary failures；23 restoration-only；1 overlap | Not claimed |
| Restoration 失败可以被 conventional finite-forecast endpoint 完全捕捉 | 23 条 restoration-only failures | Not claimed |

## 8. Robustness

| 主张 | 证据 | 状态 |
|---|---|---|
| Deep 六效应在 primary、median、winsorized、trend-excluded、R13、R30 下符号稳定 | `data/derived/robustness_effects.csv`；`data/generated/robustness_table.tex`；`figures/fig_robustness.pdf` | Primary-supported（符号）/Conditional（幅度） |
| 经典 gap 在 median、winsorized、trend-excluded、R13、R30 下均为正 | `data/derived/robustness_effects.csv`；`data/derived/claim_summary.json` | Primary-supported（符号）/Conditional（幅度） |
| 经典 median gap 为 0.127，winsorized gap 为 0.402，trend-excluded gap 为 0.303 | 同上 | Conditional/descriptive |
| R13 与 R30 的效应完全相同 | `data/audit/deep_r13_vs_r30.csv`；`data/derived/robustness_effects.csv` | Not claimed |
| Trend-excluded 后 deep effect 不变 | 六个 trend-excluded effects 均更小但同号 | Not claimed |

## 9. Scope and transfer

| 主张 | 证据 | 状态 |
|---|---|---|
| 本论文直接评估 classical transformations | 十个 classical transformations；无 RevIN/EMD/VMD | Primary-supported |
| 本论文直接评估 RevIN、EMD/VMD、learned decomposition | 无此类实验 | Not claimed |
| 本论文建立普遍非平稳边界 | 只覆盖 synthetic DGPs 与两类模型库 | Not claimed |
| 本论文建立 calibration、decision utility 或 probabilistic forecasting 结论 | 主终点为 MASE/sMAPE | Not claimed |
| 直接 lineage-level claims 仍需新实验 | Discussion 中的 bridge conditions | Conditional/mechanistic |
## 10. Study 2: M4 rolling-origin validation

| Claim | Evidence | Status |
|---|---|---|
| M4 primary grid contains 485 series and 582,000 model cells | `data/real/m4_classic_full_summary.json`; `data/real/derived/classic_cells.csv` | Primary-supported |
| Model fit success is 99.960% and primary success is 98.478% | `data/real/m4_classic_full_summary.json`; `data/real/audit/m4_classic_full_audit.json` | Primary-supported |
| Restoration-valid success is 97.899%, with 3,370 restoration-only failures | `data/real/m4_classic_full_summary.json`; `data/real/derived/classic_failures.csv` | Primary-supported |
| Box--Cox primary success is 85.17% and restoration-valid success is 79.38% | `data/real/m4_classic_full_summary.json` | Primary-supported (descriptive external validation) |
| Hourly seasonal differencing wins in 86.72% of paired cells | `data/real/derived/classic_cells.csv`; `reports/real_data_full_audit.md` | Conditional/descriptive |
| Hourly ordinary differencing wins in only 22.56% of paired cells | same | Conditional/descriptive |
| Daily seasonal differencing is generally harmful (win rate 34.31%) | same | Conditional/descriptive |
| Monthly transformation effects are close to zero | same | Conditional/descriptive |
| Diagnostic-matched transformations win in 68.30% of Hourly cells and are harmful in 31.40% | `data/real/derived/m4_b1_matched_summary.csv`; `data/real/derived/m4_b1_by_transform.csv` | Conditional/descriptive |
| Daily and Monthly matched transformations do not guarantee uplift | `data/real/derived/m4_b1_matched_summary.csv` | Conditional/descriptive |
| Odd--even diagnostic-signature kappa is 0.098 for Daily, 0.308 for Monthly, and 0.486 for Hourly | `data/real/derived/m4_b2_stability.csv` | Conditional/descriptive |
| M4 results establish an official M4 test or OWA ranking | none | Not claimed |
| Diagnostic maps are ground truth | none; maps are constructed from ADF/KPSS, seasonal strength, variance, and a break proxy | Not claimed |
| Frequency differences are causal frequency effects | none; frequencies differ in series composition and horizons | Not claimed |
| M4 results directly estimate RevIN, EMD, VMD, or learned decomposition | none | Not claimed |
# 2026-12-10 修复后新增证据

| Claim | Evidence | Status |
|---|---|---|
| 深轨 R30 与主表在排除 identity 后完全一致 | `data/derived/robustness_effects.csv`；`data/deep/analysis/primary_effects.csv` | Primary-supported |
| 经典 matched win rate 的 DGP-cluster 区间为 46.22–58.57% | `data/derived/classic_dgp_cluster_ci.csv` | Sensitivity |
| 经典 author-facing gap 在剔除完整 log/Box–Cox 家族后为 0.088 [-0.049, 0.181] | `data/derived/classic_gap_sensitivity_author_facing.csv` | Conditional/descriptive |
| 深轨 sMAPE 六效应方向均为正 | `data/derived/deep_smape_effects.csv` | Secondary metric |
| M4 diagnostic-matched 对比已按 series-cluster bootstrap 报告 | `data/real/derived/m4_cluster_ci.csv`；`data/generated/m4_cluster_ci_table.tex` | Conditional/descriptive |
| M4 诊断稳定性与 matched win rate 呈正相关，但当前为重叠-origin 探索性关联 | `data/real/derived/m4_stability_benefit_association.csv` | Exploratory |
| 新增 boxcox_bounded、yeojohnson、asinh 变换且 round-trip 测试通过 | `tests/test_extended_transforms.py` | Engineering validation |
## 2026-12-11 最终实验证据

| Claim | Evidence | Status |
|---|---|---|
| 五个初始化 offset 下六个 deep 主效应全部同号 | `data/derived/deep_seed_variance.csv` | Primary-supported |
| 近似 seed variance share 约 5.8%–26.8% | `data/derived/deep_seed_variance.csv` | Historical/approximate; superseded by balanced ANOVA |
| 90 个 DGP–model–horizon 单元中 4 个跨 offset 符号变化 | `data/derived/deep_seed_unit_effects.csv` | Descriptive |
| 经典轨 unrestricted Box–Cox 为 10/8,100 非有限还原 | `data/derived/restoration_family_summary.csv` | Primary-supported |
| 深轨 unrestricted Box–Cox 为 6/3,240 非有限还原 | `data/derived/restoration_family_summary.csv` | Primary-supported |
| bounded Box–Cox 将经典/深轨失败降到 3/3 | `data/derived/restoration_family_summary.csv` | Primary-supported |
| Yeo–Johnson 和 asinh 在两组对照中均无 nonfinite failure | `data/derived/restoration_family_summary.csv` | Primary-supported |
| Box–Cox failure 是 parameterization-dependent boundary，而非 family-level impossibility | `restoration_family_summary.csv`；`restoration_family_paired.csv` | Primary-supported |
| offset 3 采用混合 CPU/GPU 执行 | 原始 `device` 列 | Descriptive/sensitivity |

## 2026-12-12 WP8 label-audit enhancement

| Claim | Evidence | Status |
|---|---|---|
| Mean/median/winsorized held-out selection gives 7/18, 5/18, and 6/18 classical concordant DGPs | `data/generated/wp8_label_selection_table.tex`; `fuxian/output/wp8_label_audit_20261212/wp8_selection_summary.csv` | Descriptive |
| The corresponding deep counts are 7/15, 9/15, and 7/15 | same | Descriptive |
| Selection bootstrap author-share intervals are 23.0--33.3% (classical) and 35.6--50.0% (deep) | `wp8_selection_bootstrap.csv` | Bootstrap uncertainty |
| Mean modal-selection probability is 0.634 classical and 0.677 deep | same | Descriptive |
| Author map misses an available beneficial transformation in 26.7% of mapped classical cells and 24.4% of deep cells | `data/generated/wp8_oracle_table.tex`; `wp8_oracle_cell_diagnostics.csv` | Oracle-assisted descriptive |
| Mean held-out selection misses an available beneficial transformation in 35.1% of mapped classical cells and 24.4% of deep cells | same | Oracle-assisted descriptive |
| Cross-fitted non-identity ΔMASE is -0.698 classical and -1.861 deep; author-matched-only ΔMASE is -0.615 and -1.612 | `data/generated/wp8_crossfit_table.tex`; `wp8_crossfit_summary.csv` | Cross-fitted descriptive |
| The author map or the data-driven map is ground truth | no independent ground truth | Not claimed |
| The oracle-assisted categories identify causal mapping errors | post-hoc descriptive categories only | Not claimed |



## 2026-12-13 Gate 1 and representation bridge

| Claim | Evidence | Status |
|---|---|---|
| Balanced-design ANOVA separates DGP, initialization, DGP×initialization, replication, and residual variance | `data/generated/deep_variance_partition_table.tex`; `data/derived/deep_variance_partition.csv`; `fuxian/scripts/analyze_formal_variance.py` | Primary-supported descriptive |
| Initialization main effect is 0.01--0.15% of effect sum of squares | same | Primary-supported descriptive |
| DGP×initialization interaction is 0.17--1.79% of effect sum of squares | same | Primary-supported descriptive |
| Validation-selected policy improves mean ΔMASE by 0.186 classical and 0.241 deep relative to author prior | `data/generated/policy_summary_table.tex`; `data/generated/policy_paired_table.tex`; `fuxian/output/policy_comparison_20261212/policy_paired_difference.csv` | Conditional/descriptive |
| Validation selection is better in only 39.0% classical and 33.0% deep cell--replication pairs | same | Conditional/descriptive |
| Hourly−Daily matched-win difference is 0.213 [0.190, 0.236] | `data/generated/m4_frequency_contrast_table.tex`; `data/real/derived/m4_frequency_contrasts.csv` | External descriptive |
| Hourly−Monthly gap difference is 0.253 [0.228, 0.279] | same | External descriptive |
| RevIN median matched-gap attenuation is 0.448, 0.978, and 1.021 at horizons 4, 12, and 24 | `data/generated/bridge_gap_table.tex`; `fuxian/output/representation_bridge_analysis_20261213/bridge_gap_summary.csv` | Conditional bridge |
| Auto-ARIMA median matched-gap attenuation is 0.078, 0.036, and 0.104 | same | Conditional bridge |
| The matched effect is representation-dependent on the four-DGP bridge subset | bridge results + baseline comparisons | Conditional/descriptive |
| RevIN universally removes transformation benefit | bridge is four DGPs and 15 reps; effect persists in some DGPs | Not claimed |
| Auto-ARIMA establishes a general model-capacity law | single bridge arm, four DGPs | Not claimed |
| Frequency contrast is a causal frequency effect | frequencies differ in series composition, horizons, and sample size | Not claimed |
| 5.8--26.8% approximate seed share is the final variance decomposition | superseded by balanced ANOVA partition | Superseded |

