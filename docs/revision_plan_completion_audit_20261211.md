# 审稿修改方案完成度审计

- 日期：2026-12-11
- 对照文件：`reports/revision_plan_reviewer_2026-12-10.md`
- 目的：判断方案是否全部完成、缺陷是否全部补齐
- 结论：**没有全部完成。P0 核心工作大部分完成，P1/P2 和部分补充审计仍未完成。**

---

## 1. 工作包状态

| 工作包 | 状态 | 已完成内容 | 仍缺内容 |
|---|---|---|---|
| WP0 数字对账与统计口径 | 基本完成 | R30/主表 identity 口径修复；bootstrap 描述修正；sMAPE；M4 极端 MASE 诊断 | anchor sensitivity 仍有正文强调残留 |
| WP1 逐变换贡献、尾部、DGP 聚类 | 部分完成 | 逐变换贡献；剔除敏感性；DGP-cluster；sMAPE | held-out 选择规则的 median/winsor/bootstrap 不确定性未做 |
| WP2 有界 Box–Cox/Yeo–Johnson/asinh | 基本完成 | 完整经典/深轨对照；λ 诊断；配对失败和 MASE 差异 | 多重 λ 边界敏感性未做；诊断图未单独成图 |
| WP3 多种子与方差分解 | 基本完成 | 5 个 offset；六效应；seed variance；sign reversal | 设备差异未做成正式方差分量；offset 3 为 mixed CPU/GPU |
| WP4 M4 聚类、衰减、外部效度 | 部分完成 | series-cluster；sMAPE；稳定性-收益探索性关联；抽样说明 | 全频率扩展未做；独立 split-origin confirmation 未做 |
| WP5 T/周期/混合结构边界扫描 | 未完成 | 无 | T、频率、周期、multi-season、mixed DGP 扫描 |
| WP6 逐窗口 z-score/RevIN 桥接 | 未完成 | 无 | 简化 RevIN、DLinear/PatchTST |
| WP7 系统还原策略比较 | 未完成 | 仅有原 1,350-cell anchor sensitivity | 末值/k均值/模型水平/趋势外推/seasonal naive 等系统比较 |
| WP8 标签审计稳健化与 oracle | 未完成 | 无 | median/winsor selection、selection bootstrap、oracle 对照 |
| WP9 概率、解析、决策策略 | 未完成 | 无 | coverage/CRPS、AR(1) MSFE、decision regret |

---

## 2. 审稿意见逐条状态

| 审稿意见 | 当前状态 | 说明 |
|---|---|---|
| 1. 单种子 + 小样本 | 大部分补齐 | 5 个 offset 已完成；seed variance 5.8–26.8%；仍有混合设备问题 |
| 2. 均值尾部/匹配组不对称 | 大部分补齐 | 逐变换贡献和剔除敏感性已完成；held-out 选择尾部不确定性未做 |
| 3. 还原边界可能是实现伪影 | 核心补齐 | bounded Box–Cox、YJ、asinh 已完成；结论已降级为参数化依赖 |
| 4. 数字不一致/统计推断 | 大部分补齐 | 口径修复、sMAPE、DGP cluster 已完成；设备混杂未纳入正式模型 |
| 5. 留出标签审计 | 部分补齐 | 现有审计仍使用 mean MASE；median/winsor selection 和 oracle 未做 |
| 6. M4 外部效度 | 部分补齐 | cluster、sMAPE、稳定性关联已完成；全频率/更多序列未做 |
| 7. 固定 T/周期，边界扫描 | 未补齐 | 标题中的 boundary 仍主要来自固定 18-DGP 网格 |
| 8. 缺 YJ/asinh/RevIN 等 | 部分补齐 | YJ/asinh 已完成；RevIN、DLinear、PatchTST、MSTL 未做 |
| 次要：防御性写作 | 未系统处理 | 免责声明和 limitation 仍可压缩 |
| 次要：图表信息量 | 未系统处理 | 图 3–5 尚未合并/重排 |
| 次要：MASE 分母 | 已处理 | 已在 M4 段落修正极端 MASE 的诊断 |
| 次要：两套 mismatch 定义 | 未简化 | paper-facing/author-facing 仍并列 |
| 次要：horizon/训练长度比 | 未专门讨论 | 有效窗口已记录，但没有专门敏感性分析 |

---

## 3. 已足以支撑的当前结论

可以保留：

1. 在所测 classical transformations、15/18 DGP、五模型/两模型和固定训练协议下，matching 可以降低平均伤害，但不保证逐格 uplift；
2. 效应依赖 DGP、model、horizon、transform composition 和 restoration rule；
3. 有限变换尺度预测不等于有效还原预测；
4. Box–Cox 的失败在受限 λ、Yeo–Johnson 和 asinh 下显著缓解，因此不能升级为 family-level impossibility；
5. 五个 offset 下六个深轨主效应同号，但 seed variance 不可忽略；
6. M4 是频率特定的 external descriptive validation，不是 official M4 test。

---

## 4. 仍会影响审稿的缺口

按优先级：

### 高

1. **WP8：标签审计仍可能被批评**  
   当前仍用 mean MASE selection，没有 median/winsor selection、selection bootstrap 和 oracle 对照。

2. **WP5：标题中的 boundary conditions 仍缺少 T/周期扫描**  
   目前 boundary 主要是固定 220/52 网格下的条件边界，不是随采样制度移动的边界。

3. **WP7：还原策略仍是 1,350-cell exploratory**  
   没有系统比较 admissible anchors，因此“restoration rule 是边界维度”仍只有局部证据。

### 中

4. **WP6：RevIN 桥接实验未做**  
   论文可以做 scope disclaimer，但这会限制贡献上限。

5. **WP4：M4 全频率/更多序列未做**  
   目前 485 series、三频率，外部效度有限。

6. **设备混杂**  
   offset 3 是 CUDA/CPU 混合；正式 seed variance 需要把 device 作为协变量或分层变量报告。

### 低

7. 图表合并与防御性写作压缩；
8. paper-facing/author-facing 二选一；
9. horizon/训练窗口比例敏感性；
10. 概率预测、AR(1) 解析和 decision regret。

---

## 5. 当前是否可以投稿

### 可以作为“所测固定因子网格下的受控边界审计”

如果目标期刊接受：

- synthetic DGPs；
- 固定 T=220、seasonality=52；
- classical transformations；
- 不直接评估 RevIN/EMD/VMD；
- restoration family 只到 Box–Cox/YJ/asinh；

那么当前稿件的主线已经基本自洽。

### 不能声称

- 已经建立随 T/频率/多季节性变化的完整 boundary theory；
- 已经解决标签审计的 oracle 识别问题；
- 已经证明所有 restoration anchors 的稳定性；
- 已经证明 RevIN/modern normalization 的迁移结论。

---

## 6. 建议的下一步

若时间有限，优先补：

1. WP8：median/winsor selection + selection bootstrap + oracle 对照；
2. WP7：至少 3–4 个 admissible anchor 的系统比较；
3. WP5：只做代表性 DGP 的分阶段 T/周期扫描，不做全笛卡尔积；
4. 正文把 boundary claim 收紧为“fixed-grid conditional boundaries”。

如果时间充足，再做：

5. 简化 RevIN / 逐窗口 z-score；
6. M4 六频率分层扩展；
7. 概率预测和解析 AR(1) 结果。

---

## 7. 最终判断

- **核心 P0 缺陷：大部分已补齐。**
- **所有审稿缺陷：没有全部补齐。**
- **当前论文可用于固定 classical-transform 网格的受控边界审计。**
- **若审稿人要求完整 boundary mechanics、oracle 标签识别或系统 restoration policy 比较，仍需继续补实验。**
