# 最终收敛报告

- 日期：2026-12-13
- 工作目录：`D:\xuexi\yanjiusheng\非平稳\boundary_paper`
- 实验目录：`D:\xuexi\yanjiusheng\预印本复现\fuxian`
- 环境：`D:\xuexi\yanjiusheng\预印本复现\.venv`
- 状态：WP8、Gate 1 与 Representation Bridge 已完成并冻结；实验停止，进入最终写作与编译收口
- 未检查任何哈希文件

---

## 1. 最终贡献

论文最终收敛为三条证据主线，不再保留“五问—五贡献”的并列结构。

### C1. Matching 降低平均伤害，但不保证逐格 uplift

在测试的 classical transformations、synthetic DGPs、模型库、horizon 和 restoration rules 下：

- 经典 matched win rate：51.75% [50.59, 52.84]；
- 经典 matched harm rate：47.99% [46.95, 49.10]；
- 经典 mismatched transformation win rate（排除 identity）：38.37% [37.78, 38.95]；
- 经典 mismatched-minus-matched gap（排除 identity）：0.384 [0.270, 0.458]；
- 排除 log/Box–Cox family 后，gap 降为 0.088 [-0.049, 0.181]；
- 深轨 matched win rate：63.77%，harm rate：36.23%；
- 深轨六个主效应全部为正，点估计 0.775–2.386。

可成立主张：matching 是平均 harm-avoidance 设计，不是逐格 uplift 保证；效应依赖 transform composition、model、horizon、DGP 和 restoration rule。

### C2. Label source 与 initialization 是实质设计变量

WP8 使用现有 30 组 replication 结果完成，没有训练新模型。

| 规则 | 经典 concordant | 深轨 concordant | 经典 author share | 深轨 author share |
|---|---:|---:|---:|---:|
| Mean selection | 7/18 | 7/15 | 29.3% | 44.4% |
| Median selection | 5/18 | 9/15 | 26.7% | 41.1% |
| Winsorized 5–95 | 6/18 | 7/15 | 29.3% | 47.8% |

Selection bootstrap（2,000 次，固定种子）：

- 经典 author-cell share：23.0–33.3%；concordant DGP 数：4–7；
- 深轨 author-cell share：35.6–50.0%；concordant DGP 数：5–9；
- mean modal-selection probability：经典 0.634，深轨 0.677；
- 至少 80% bootstrap draws 选中同一 modal transform 的 cell 比例：经典 26.7%，深轨 33.3%。

Oracle-assisted 描述性诊断：

- 无任何有益非 identity transform 的 cell（15 个非空 author-map DGP）：经典 10.7%，深轨 5.6%；
- 存在有益 transform、但 author-matched set 不包含它的 cell：经典 26.7%，深轨 24.4%；
- 存在有益 transform、但 mean held-out selector 选到有害 transform 的 cell：经典 35.1%，深轨 24.4%。

交叉拟合 oracle-assisted 对照：

- unrestricted non-identity：经典 ΔMASE = -0.698，深轨 = -1.861；
- author-matched only：经典 ΔMASE = -0.615，深轨 = -1.612。

解释：author map 有信息价值，但不是无约束最优；label source 和 selection uncertainty 会改变匹配结论。

Initialization：

- 五个 offset 下六个 deep effect 全部同号；
- 效应均值范围 0.789–2.372；
- seed variance share 5.8–26.8%；
- 86/90 个 DGP–model–horizon units 跨 offset 保持同号；
- offset 3 为 mixed CPU/GPU 执行，已作为描述性条件保留。

### C3. Restoration 是独立端点，Box–Cox failure 依赖参数化

- 深轨 original grid：5 个 primary failures + 23 个 restoration-only failures；
- restoration-valid endpoint：32,372/32,400；
- unrestricted Box–Cox nonfinite restoration：经典 10/8,100，深轨 6/3,240；
- bounded Box–Cox：经典 3/8,100，深轨 3/3,240；
- Yeo–Johnson：两组均 0 failure；
- asinh：两组均 0 failure；
- paired median MASE differences against unrestricted Box–Cox 接近零。

可成立主张：finite transformed forecast 不等于 valid restored forecast；观察到的 Box–Cox boundary 是 parameterization- and support-dependent，而不是 family-level impossibility。

### C4. M4 是频率特定的 external descriptive validation

- 485 series；
- 582,000 model cells；
- Hourly matched win：68.30% [66.74, 69.83]；
- Daily matched win：44.43% [43.54, 45.31]；
- Monthly matched win：46.87% [45.46, 48.30]；
- odd–even signature kappa：Daily 0.098，Monthly 0.308，Hourly 0.486。

可成立主张：M4 提供频率特定的外部描述性证据，不是 official M4 test、OWA reproduction 或 causal frequency-effect estimate。

---

## 2. 最终证据表

| 论文主张 | 核心证据 | 证据层级 |
|---|---|---|
| Matching 降低平均伤害但不保证 uplift | `data/generated/classic_primary_table.tex`；`data/generated/deep_primary_table.tex`；`figures/fig_harm_uplift.pdf` | Primary / conditional |
| Transform composition 改变平均 gap | `data/generated/classic_gap_sensitivity_table.tex`；`data/derived/classic_gap_sensitivity_author_facing.csv` | Primary sensitivity |
| Label source 改变匹配结论 | `data/generated/wp8_label_selection_table.tex`；`fuxian/output/wp8_label_audit_20261212/wp8_selection_summary.csv` | Descriptive / bootstrap |
| Mapping miss 与 selector error 可区分 | `data/generated/wp8_oracle_table.tex`；`wp8_oracle_cell_diagnostics.csv` | Oracle-assisted descriptive |
| Cross-fitted label-prior benchmark | `data/generated/wp8_crossfit_table.tex`；`wp8_crossfit_summary.csv` | Cross-fitted descriptive |
| Initialization 是设计变量 | `data/generated/deep_seed_variance_table.tex`；`wp8_audit_manifest.json` 中的 seed 设计 | Descriptive sensitivity |
| Restoration 是独立端点 | `data/generated/restoration_table.tex` | Primary endpoint |
| Box–Cox failure 依赖参数化 | `data/generated/restoration_family_table.tex`；`restoration_family_paired_table.tex` | Primary family comparison |
| M4 频率特定外部证据 | `data/generated/m4_cluster_ci_table.tex`；`paper_sections/study2_m4_results.tex` | External descriptive |

WP8 代码与完整结果：

- 脚本：`D:\xuexi\yanjiusheng\预印本复现\fuxian\scripts\wp8_label_audit.py`
- 结果目录：`D:\xuexi\yanjiusheng\预印本复现\fuxian\output\wp8_label_audit_20261212`
- Bootstrap：2,000 draws；selection seed：20261212；cross-fit seed：20261313；
- 划分：validation replications 0–14；evaluation replications 15–29；
- winsorization：5th–95th percentile。

---

## 3. 仍存在的 limitation

1. 合成设计固定 T=220、seasonal period=52，不估计长度、频率或多季节性边界函数。
2. 模型库包含五个 classical estimators 与两个 deep architectures，足以展示异质性，不足以建立 general model-capacity law。
3. Deep initialization 的 offset 3 为混合 CPU/GPU；设备效应未作为正式 variance component 估计。
4. 主终点为 point-forecast MASE/sMAPE；不估计 calibration、CRPS、decision regret。
5. Author map 是理论 prior；held-out map 和 oracle-assisted categories 是描述性 benchmark，不是 ground truth。
6. M4 使用 training series 的内部 rolling-origin protocol，不是 official M4 test set，也不是 causal frequency design。

这些 limitation 已在正文中以 scope 条件呈现，不作为整篇论文的失败叙事。

---

## 4. 没有执行的扩展及原因

| 未执行项 | 原因 |
|---|---|
| WP5 全 T/frequency/multi-seasonality scan | 会改变论文为完整 boundary theory；当前主张已收缩为 fixed-grid conditional audit |
| RevIN / DLinear / PatchTST full bridge | 属于不同 lineage，需要独立 factorial design |
| Probabilistic forecasting / CRPS / decision regret | 属于不同 endpoint，不能由当前 point-forecast evidence 支持 |
| Complete M4 frequency expansion | M4 仅承担 external descriptive validation |
| Full admissible restoration-anchor grid | restoration 核心已由 endpoint + parameterization sensitivity 支撑，不自动开启第二个实验包 |
| Oracle model 对 mapping error 的严格识别 | 现有数据只能做 oracle-assisted descriptive comparison |
| Hash checks | 按本轮硬约束不检查任何哈希文件 |

---

## 5. 最终允许声称的内容

1. 在测试网格内，matched transformations 降低平均伤害，但不保证逐格 uplift。
2. Transform composition、label source 和 initialization 会改变 effect 的方向、幅度或不确定性解释。
3. Restoration 必须作为独立端点评价；观察到的 Box–Cox failure 依赖参数化与数值 support。
4. M4 提供频率特定的 external descriptive validation。

## 6. 禁止声称的内容

1. Matching 普遍有效，或所有 matched transformations 都优于 mismatched transformations。
2. 本文建立了覆盖 T、frequency、multi-seasonality 的完整非平稳 boundary theory。
3. Author map 或 held-out data-driven map 是 ground truth。
4. 已严格识别所有 mapping error，或已证明 model inability 是唯一机制。
5. Box–Cox family 本质上不可能完成 restoration。
6. 本文完成 official M4 test、OWA ranking 或 causal frequency-effect estimation。
7. 结论直接迁移到 RevIN、adaptive normalization、EMD/VMD 或 learned decomposition。
8. 本文提供 calibration、CRPS、decision utility 或 probabilistic forecasting 结论。
9. 用未执行扩展或未检查哈希结果填补当前 claim。

---

## 7. 编译与交付验证

- 主文：`main.pdf`，12 页；
- 补充材料：`supplement.pdf`，15 页；
- LaTeX Error：无；
- Undefined reference：无；
- Overfull/Underfull box：无；
- 摘要：247 words；
- 主文三贡献结构：C1 matching、C2 label/initialization、C3 restoration + M4 external block；
- Discussion：三条机制收口；
- Conclusion：只强化 takeaway，没有新增自我否定。

最终定位：**一篇固定因子网格下的受控实证/方法论文，而不是完整 boundary theory。**




---

## 8. 审稿问题核查后的口径修正

- 正文 classical primary mismatched 定义统一为 **排除 identity**：win rate 38.37%，gap 0.384 [0.270, 0.458]；
- full-set（含 identity）33.94% 与 0.369 保留为敏感性定义；
- author-facing transform-composition sensitivity：exclude Box--Cox 0.299 [0.178, 0.380]；exclude log/Box--Cox family 0.088 [-0.049, 0.181]；
- 代码：`D:\xuexi\yanjiusheng\预印本复现\fuxian\scripts\wp1_author_facing_sensitivity.py`；
- 结果：`D:\xuexi\yanjiusheng\预印本复现\fuxian\output\wp1_author_facing_20261212\classic_gap_sensitivity_author_facing.csv`；
- 六效应 BH 族来自 `deep/PREREGISTRATION.md` 的预注册固定 `2 models × 3 horizons = 6`；
- deep initialization offsets 固定 DGP sequence 与 transform pairing，仅改变初始化和训练 shuffle；
- M4 Monthly ordinary-difference 缺失值已补为 42.82%；Daily matched win 明确标注为 map-conditional descriptive result；
- restoration anomaly 的集中位置已补入正文机制段。


---

## 2026-12-13 Gate 1 + Representation Bridge 更新

- 正式方差分解替代了近似 seed-variance share：initialization 主效应 0.01--0.15%，DGP×initialization 0.17--1.79%，DGP 35.8--76.1%，replication 13.4--55.0%，residual 4.8--21.7%；
- validation-selected policy 相对 author prior 的平均 improvement：classical 0.186，deep 0.241；selected-better rate 39.0% / 33.0%；
- M4 frequency contrast：Hourly−Daily gap difference 0.213 [0.190, 0.236]；Hourly−Monthly 0.253 [0.228, 0.279]；
- Auto-ARIMA bridge：1,800/1,800 ok，median attenuation 0.078/0.036/0.104；
- GRU+RevIN bridge：1,800/1,800 ok，median attenuation 0.448/0.978/1.021；
- 结论更新为 representation-dependent matched effect；
- 主文 13 页，补充材料 15 页，摘要 250 words；
- 训练已停止，不启动第二个训练包。

详见 `reports/gate1_gate2_results_20261213.md`。

