# 论文贡献与实验说明充分性判定

- 日期：2026-12-12
- 目标：判断当前证据能否支撑一篇完整、聚焦、不“四不像”的论文
- 原则：允许一个有界增强包；禁止无限扩张
- 不检查任何哈希文件

---

## 1. 总体判断

当前证据**足以支撑一篇受控实证/方法论文**，但不足以支撑一篇完整的非平稳边界理论论文。

最适合的论文定位：

> 一篇 classical pre-forecast transformation 的 factorial audit：区分 harm avoidance、conditional uplift、label source、initialization sensitivity 和 restoration endpoint。

不适合的定位：

> 一个覆盖 T、频率、多季节性、所有模型谱系和所有还原规则的完整 boundary theory。

因此，论文贡献不需要靠继续扩大实验数量来“补厚”，而需要把现有三条证据链讲透。

---

## 2. 贡献充分性

### 贡献 1：Harm avoidance 与 conditional uplift 的区分

**充分性：强。**

支撑：

- 81,000 classical cells；
- 32,400 deep cells；
- 18 DGPs、10 transformations、3 horizons、30 replications；
- 5 个 classical models、MLP/GRU；
- matched vs mismatched、win/harm、DGP-cluster、逐变换贡献、sMAPE。

可以成立的主张：

> Matching 主要降低平均伤害，不保证逐格 uplift；平均 gap 对 transform composition 和尾部高度敏感。

### 贡献 2：Label source 与 initialization 是设计变量

**充分性：中等偏强。**

支撑：

- author map vs held-out map；
- 7/18 classical DGPs、7/15 deep DGPs 达到 40% concordance；
- 5 个 initialization offsets；
- 六个主效应全部同号，seed variance share 5.8%–26.8%；
- 86/90 units 跨 offset 保持同号。

仍缺：

- median/winsorized held-out selection；
- selection bootstrap uncertainty；
- oracle-assisted mapping/model comparison。

判断：

> 足以作为论文核心设计变量之一，但如果审稿人要求严格区分 mapping error 和 model inability，需要唯一的有界增强包。

### 贡献 3：Restoration endpoint 与 parameterization-dependent boundary

**充分性：强。**

支撑：

- original deep grid：5 primary failures + 23 restoration-only failures；
- restoration-family experiment：classic 8,100 cells、deep 3,240 cells；
- unrestricted Box–Cox failures：classic 10 / deep 6；
- bounded Box–Cox：3 / 3；
- Yeo–Johnson：0 / 0；
- asinh：0 / 0；
- paired median MASE differences near zero。

可以成立的主张：

> 有限变换尺度预测不等于有效原始尺度还原；Box–Cox 的失败边界是 parameterization-dependent，不是 family-level impossibility。

### 贡献 4：M4 external descriptive validation

**充分性：中等。**

支撑：

- 485 series；
- 582,000 model cells；
- series-cluster inference；
- odd-even stability 与 matched benefit 探索性关联；
- 明确不是 official M4 test，不是因果频率效应。

判断：

> 足以作为 external descriptive evidence，不足以作为完整 M4 外部效度研究。

---

## 3. 实验说明充分性

主文目前需要补强的是“解释完整度”，不是继续堆实验。

必须让读者清楚看到：

1. 每个实验模块的 cells、DGP、transforms、models、horizons、reps；
2. 哪些是 confirmatory，哪些是 descriptive，哪些是 exploratory；
3. bootstrap 和 cluster 的重抽样单位；
4. 失败格如何保留、如何进入分母；
5. held-out selection 的 0–14 / 15–29 切分；
6. M4 的 materialization、K=8 origins、series-cluster；
7. restore endpoint 与 round-trip audit 的区别；
8. 五 offset 的 mixed CPU/GPU 执行；
9. Box–Cox λ 约束和 YJ/asinh 对照；
10. 固定 T=220、period=52 的范围限制。

建议在正文加入一张“实验模块与证据层”表，在补充材料保留详细表。

---

## 4. 唯一有界增强包

### 推荐包 A：WP8 标签审计稳健化

理由：label source 是核心贡献之一，当前弱点最集中。

最小范围：

- 用现有 held-out results 做 median selection；
- 用现有 held-out results 做 winsorized selection；
- 对 selection 做 replication bootstrap；
- 如现有模拟结构允许，加入一个 oracle-assisted comparator；
- 不新增大型模型网格。

完成后可以更强地主张：

> label source 不是可选工程设置，而是会改变匹配结论的设计变量。

### 可选包 B：代表性 restoration-anchor 比较

只在论文仍把“restoration policy”作为核心贡献时执行。

最小范围：

- 3–4 个 DGP；
- 3–4 个 models；
- 3 个 anchors；
- 固定 transforms 和 horizons；
- 不做完整 admissible-rule 网格。

如果时间或算力有限，直接不做，把论文写成“restoration endpoint + parameterization sensitivity”。

---

## 5. 不必要或不应再做的扩展

- WP5 全 T/频率扫描；
- WP6 RevIN/DLinear/PatchTST 全套桥接；
- WP9 概率预测/解析/decision 全套；
- M4 全频率大规模扩展；
- 为每一个局部 negative result 新建实验。

这些扩展会改变论文重心，不会提高当前主线的完整度。

---

## 6. 最终写作判断

### 当前足够写成

- 一篇 controlled factorial audit；
- 一篇 restoration endpoint + family sensitivity paper；
- 一篇 label/initialization design-variable paper。

### 当前不足以写成

- 完整 boundary theory；
- 全模型谱系比较；
- 概率预测或决策论文；
- 完整 M4 external validity paper。

### 最终建议

1. 执行且只执行 WP8 有界增强包；
2. 完成后停止实验；
3. 将实验模块说明表、证据层表和 inference 说明补齐；
4. 按 anti-defensive-writing 原则重写摘要、引言、结果、讨论、结论；
5. 不再因单个审稿点自动开启新实验。
