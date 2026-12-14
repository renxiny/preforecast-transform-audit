# 最终实验结果摘要

- 日期：2026-12-11
- 目的：记录用于论文写作的冻结结果，不检查哈希
- 主文：`main.pdf`
- 补充材料：`supplement.pdf`

---

## 1. 种子敏感性

五个 offset：

- offset 0：CUDA
- offset 1：CPU
- offset 2：CPU
- offset 3：CUDA 21,180 格 + CPU 5,820 格
- offset 4：CPU

每套结果均覆盖 15 DGP × 10 transformations × 2 models × 3 horizons × 30 replications。

| 模型 | horizon | 五 offset 均值 | 最小 offset 均值 | 最大 offset 均值 | seed SD | seed variance share |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 4 | 0.947 | 0.875 | 0.989 | 0.557 | 17.3% |
| GRU | 12 | 1.540 | 1.510 | 1.586 | 0.487 | 5.8% |
| GRU | 24 | 0.970 | 0.817 | 1.128 | 1.618 | 26.8% |
| MLP | 4 | 0.789 | 0.754 | 0.809 | 0.467 | 18.1% |
| MLP | 12 | 0.925 | 0.902 | 0.949 | 0.510 | 10.8% |
| MLP | 24 | 2.372 | 2.217 | 2.458 | 1.598 | 12.2% |

结论：

- 六个主效应在五个 offset 上全部保持同号；
- 初始化方差不可忽略，seed variance share 为 5.8%–26.8%；
- 90 个 DGP × model × horizon 单元中，4 个在五 offset 上出现符号变化，占 4.4%；
- 两个 quadratic-trend h=24 负向单元和 deterministic-seasonal GRU h=4 负向单元在五个 offset 上均稳定；
- deterministic-seasonal MLP h=12 接近零，是最明显的初始化敏感单元。

---

## 2. 还原族对照

### 经典轨

| Transform | Cells | Failures | Success |
|---|---:|---:|---:|
| asinh | 8,100 | 0 | 100.00% |
| boxcox | 8,100 | 10 | 99.88% |
| boxcox_bounded | 8,100 | 3 | 99.96% |
| none | 8,100 | 0 | 100.00% |
| yeojohnson | 8,100 | 0 | 100.00% |

### 深轨

| Transform | Cells | Failures | Success |
|---|---:|---:|---:|
| asinh | 3,240 | 0 | 100.00% |
| boxcox | 3,240 | 6 | 99.81% |
| boxcox_bounded | 3,240 | 3 | 99.91% |
| none | 3,240 | 0 | 100.00% |
| yeojohnson | 3,240 | 0 | 100.00% |

### Paired comparison

- bounded Box--Cox vs unrestricted Box--Cox:
  - classic mean MASE delta: -0.0148;
  - deep mean MASE delta: -0.00166;
- Yeo--Johnson 与 unrestricted Box--Cox 差异接近零；
- asinh 的 MASE 略差，但没有 nonfinite restoration。

结论：

> 观察到的 Box--Cox restoration failure 主要是 λ 参数化和训练支撑规则造成的数值实现边界，不是 Box--Cox 变换族固有的不可能性。`finite transformed forecast` 与 `valid restored forecast` 仍然是两个不同端点；Yeo--Johnson/asinh 提供了直接对照。

---

## 3. 论文最终主张

保留：

1. matching 可以降低平均伤害，但不保证逐格提升；
2. 效应依赖 DGP、model、horizon、transform composition 和 restoration rule；
3. 有限变换尺度预测不等于有效还原预测；
4. 原始 Box--Cox restoration failure 在受限 λ 和替代变换下显著缓解，不能升级为 family-level impossibility。

更新：

- 深轨主效应结论加入五 offset 初始化方差；
- 主文和补充材料加入 restoration-family 对照表；
- 摘要和结论明确“parameterization-dependent boundary”，不再使用“fundamental boundary”作为结论。

---

## 4. 文件

- `data/derived/deep_seed_variance.csv`
- `data/derived/deep_seed_unit_effects.csv`
- `data/derived/restoration_family_summary.csv`
- `data/derived/restoration_family_paired.csv`
- `data/generated/deep_seed_variance_table.tex`
- `data/generated/restoration_family_table.tex`
- `data/generated/restoration_family_paired_table.tex`
