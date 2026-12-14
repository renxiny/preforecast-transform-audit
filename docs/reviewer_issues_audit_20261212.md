# 审稿问题逐条核查与处置

- 日期：2026-12-12
- 目的：核查外部问题清单是否成立，并决定哪些内容进入正文、哪些只作为 scope、哪些不自动开新实验
- 写作原则：按 anti-defensive-writing 处理；不主动扩大 limitation，不把局部扩展要求升级为整篇论文的失败叙事

---

## 总结

| 编号 | 判定 | 处置 |
|---|---|---|
| 1 | 事实成立，但“核心缺陷”是解释性判断 | 在正文明确 T、period、lookback=52；不扩展为新 boundary theory |
| 2 | 配置事实成立，“刻意弱化”不成立 | 说明 fixed model specification 是识别设计；不新增强模型桥接 |
| 3 | 部分成立，部分误读 | 明确 5 offsets 固定 DGP/transform、仅换初始化；不声称正式 ANOVA |
| 4 | 事实基本成立 | 保持 descriptive 定位；不新增可部署策略实验 |
| 5 | 机制报告不足成立；升级 anchor 不建议 | 补 restoration anomaly 集中位置；anchor 继续放补充材料 |
| 6 | 描述性限制成立；Monthly 具体说法误读 | Daily 明确为 map-conditional；补 Monthly ordinary difference 42.82% |
| 7 | 六检验族部分不成立；identity 与重尾部分成立 | 正文改为 author-facing primary；保留 full-set 与重尾敏感性；强调六族预先固定 |
| 8 | 事实成立，但不是当前论文内部缺陷 | 保持 classical-transform scope；RevIN 属于新研究包 |

---

## 1. 固定网格与 lookback

### 判定

**事实部分成立。**

- T=220、seasonal period=52 是事实；
- deep lookback=52 也是事实；
- lookback 恰好等于一个季节周期，确实使“窗口长度效应”和“季节结构效应”无法分离。

### 不成立的部分

“因此结论必然随网格大幅改变”不是由现有数据推出的结论，而是外部效度问题。论文当前 claim 是 fixed-grid conditional audit，不是 universal boundary theory。

### 已改

- 正文明确写出 deep lookback=52，并说明它是一个固定输入条件；
- 保留“不估计 T/frequency boundary function”的 scope；
- 不新增 WP5 全扫描，不用新实验替当前叙事补洞。

---

## 2. 模型库与固定设定

### 判定

**配置事实成立。**

- ARIMA 固定 `(2,1,2)`；
- ETS 使用 additive trend；
- UCM 使用 local linear trend；
- 深度模型为 MLP 和 GRU；
- 未做逐 transform 调参。

**“刻意弱化”不是可验证事实。** 固定模型设定是 factorial identification 的一部分：若每个 transform 单独调模型，模型调参就会混入 treatment。

### 已改

- 正文明确：模型规格跨 transform 固定，是为了避免 per-transform tuning 成为 treatment 的一部分；
- 不声称 general model-capacity law；
- 不新增 DLinear / N-BEATS / RevIN 桥接实验。

---

## 3. 初始化与方差分解

### 判定

**部分成立，部分误读。**

- 主实验每格一个 initialization：成立；
- seed variance share 不可忽略：成立；
- offset 3 混用 CPU/GPU：成立；
- 正式 nested ANOVA 未做：成立。

**误读之处：** 五个 offset 并非重新抽取 DGP 或 transform 配对。代码和预注册均显示，每个 offset 保持 DGP sequence 与 transform pairing 固定，只改变 initialization seed 和 training shuffle。对同一 `(dgp, rep, horizon, model)`，五个 offset 提供五个 initialization draws。

### 已改

- 正文和补充材料明确写出该设计；
- 继续使用 “approximate descriptive variance-share decomposition”，不把它写成正式 ANOVA；
- 不新增方差分解实验包。

---

## 4. Label audit 与可部署策略

### 判定

**基本成立。**

- 40% threshold 是 descriptive；
- mean / median / winsorized selection 不是可部署策略的最优评估；
- cross-fitted comparator 明确不是 unbiased deployable policy；
- 本文没有证明 data-driven selection 系统性优于 author prior。

### 处置

保持当前 claim：label source 是 design variable，而不是提出一个最优部署策略。

- 不新增 selection-policy 实验包；
- 不把 oracle-assisted diagnostic 升级为 policy claim；
- 不把“没有评估部署策略”写成整篇论文的失败叙事。

---

## 5. Restoration 诊断、区间预测与 anchor

### 判定

**机制报告不足部分成立。**

- 失败并非仅由 Box--Cox 名称解释；
- 当前已有 family comparison 支持 parameterization dependence；
- 失败 cell 的逐格 λ / support 范围尚未系统制表；
- 区间预测、smearing、mean-vs-median back-transform 未评估，但本文 scope 是 point forecast。

**不建议采纳：把 anchor-shift 升级为主文。** anchor-shift 是 1,350-cell exploratory diagnostic，把它升级为核心结果会把较弱证据放到主战场，反而扩大攻击面。

### 已改

- 正文补 deep restoration anomaly 的集中位置：`stationary_ar2` replication 18（16 records）与 `near_unit_root_99` replication 20（8 records），集中于 log/Box--Cox 及其差分组合；
- 仍把 anchor-shift 与 full paired comparison 放在补充材料；
- 评估 point-forecast endpoint 的有限性，不新增区间回变换实验。

---

## 6. M4 外部验证

### 判定

**大部分成立，Monthly 细节误读。**

- 没有正式 frequency × treatment interaction test：成立；
- Daily kappa=0.098，map 本身 origin-dependent：成立；
- 未做 classification-uncertainty weighting：成立；
- **误读：** Table 9 中 Monthly 的 seasonal difference 是 48.20%；缺失的是 ordinary difference，现已补为 42.82%。

### 已改

- 补齐 Monthly ordinary difference 42.82%；
- 明确 Daily matched win rate 为 map-conditional descriptive result；
- 不新增 frequency×treatment 或 weighting 实验包。

---

## 7. 推断框架

### 判定

**六检验族部分不成立，identity 与重尾部分成立。**

- `deep/PREREGISTRATION.md` 明确冻结：`2 models × 3 horizons = 6`，并规定 BH family size = 6；
- “为什么不是 15×6” 的问题已在预注册中回答：确认性 family 是 model×horizon，DGP 作为分层重采样单位；
- classical mismatch 的 identity 口径确实需要统一；
- mean MASE 对重尾敏感，已有 median/winsorized 敏感性。

### 已改

- 正文明确六效应族是 deep protocol 预先固定的；
- classical 主文改为 author-facing mismatched（排除 identity）：win rate 38.37%，gap 0.384 [0.270, 0.458]；
- full-set（含 identity）33.94% 与相关敏感性保留在补充材料；
- transform composition 在 author-facing 定义下重算：exclude Box--Cox 0.299 [0.178, 0.380]；exclude log/Box--Cox family 0.088 [-0.049, 0.181]；
- 不把 median/winsorized 临时升级为 post-hoc co-primary，避免改变预定义 endpoint；保留其方向稳定性证据。

---

## 8. RevIN 与相邻方法族

### 判定

**事实成立：本文没有 RevIN / adaptive normalization / EMD/VMD / learned decomposition 的对照。**

但这不是当前 classical-transform audit 的内部逻辑错误。加入 RevIN 会改变研究问题为一个跨 lineage 的 normalization comparison。

### 处置

- 保持 classical-transform scope；
- 不在正文新增 RevIN disclaimer；
- 不新增代表性 RevIN 实验包，除非用户明确批准第二个实验包。

---

## 最终原则

1. 对事实错误或口径不一致：改正文或表格；
2. 对合理但超出当前实验范围的请求：缩小 claim 或保留在 scope/future work；
3. 对会把弱证据升级为主结论的建议：不采纳；
4. 不在结论新增自我否定；
5. 只有用户明确批准，才开启第二个实验包。

---

## 2026-12-13 执行更新

- 正式方差分解：已完成，见 `reports/gate1_gate2_results_20261213.md`；
- author-prior vs validation-selected policy：已完成；
- M4 frequency contrast：已完成，按描述性 series-cluster contrast 报告；
- Auto-ARIMA bridge：已完成 1,800/1,800 cells；
- GRU+RevIN bridge：已完成 1,800/1,800 cells；
- 区间预测/smearing、Daily 加权、全 T/frequency 扫描、DLinear/N-BEATS/PatchTST：未执行；
- Representation Bridge 完成后已停止训练，不启动第二个训练包。
