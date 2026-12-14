# 预注册：stationarityResearch 第二档复现

> 本文件在**任何实验运行之前**写入并 git commit + tag 固化。
> 固化 tag：`prereg-v2-tier2`。之后协议不得为救结论而修改；一切偏离记入 DEVIATIONS.md。

## 我要复现什么
- 论文/预印本：stationarityResearch v2（未评审预印本；复现不改变其评审状态）
- 作者仓库：https://github.com/mbsuraj/stationarityResearch
- 我锚定的 commit：`e77f30690ac76894b553f78fb2dcd06137245b86`（2026-06-09 22:08:01 -0700，本地 HEAD，v2 发布日 2026-07-08 之前的最后一个提交；全程不切换）
- 实际仓库状态：本地已有 `v0.0.1`（abd1042）与 `v0.0.2`（899eb51）两个 tag，与手册“无 tag”描述不一致，记为环境差异，不改变锚定 commit。
- 我的重复次数 R'：**30**（author R=13；另在 R'=5/13 截面上做收敛检查，属于第 8 步预注册的敏感性分析，不是选择性报告）
- 我的随机种子规则：**seed = 100000 + rep**，rep = 0..29；作者 seed 只用于第 5 步 parity 检查。
- 代表子集：主终点所需的最小格子（18 DGP × 必要的 transform/model/horizon 组合）；全量网格只做预算估算，不作为本次承诺。
- 固定环境：OMP_NUM_THREADS=1；LightGBM deterministic=True / force_row_wise=True / num_threads=1（若作者代码未暴露该参数，照抄作者调用并记录为偏离）。

## 我只认这三个主终点
1. 对症（matched）vs 不对症（mismatched）：对症胜率、两者平均 MASE 的差。
   主口径：正文“对症 vs 不对症”。次口径：“对症 vs 什么都不做”，也跑也报。
   胜率 = 在 replication 内配对后 MASE 严格更小的格子占比。
2. 5 个 preprocessing selector 的后悔值排序。只判排序，不判绝对数值；报 Kendall τ。
3. 在 linear_trend 假数据上，“盲目差分”是否让预测变差。只看符号。

## 次终点（可裁）
- 异方差数据上 log / Box-Cox 是否优于不加工
- h=24 那三条误差
- 中介分析 Path C 符号（未安装 StationarityToolkit 时整块降级为“转引作者结果”）

## 判定级别
- L1 方向：关键对比符号一致。
- L2 排序：5 个 selector 后悔值全序一致；对症>不对症胜率序一致。报 Kendall τ。
- L3 效应量：点估计在作者值 ±15% 以内，且 bootstrap 95% CI 覆盖作者值。
- **L1+L2 未通过时只写 “direction and ordering independently reproduced” 之外的事实，不得写 magnitudes replicated。**

## 我承诺
- 所有跑过的格子都报告，包括失败格；失败格数量与位置作为诊断量。
- 不为了救结论改协议；若 L1 不通过，照实写“无法复现方向”。
- 统计口径（seed 注入、切分、MASE 分母、regret、matched 映射、失败格、BH 族大小）逐字从 src/ 抄录到 protocol_extraction.md 后才开跑。
- 每个关键对比报 bootstrap 95% CI（按 replication 重抽样）与 MC 标准误。
- 结果落盘长表主键 = (dgp, transform, model, horizon, rep, seed)，附 SHA256SUMS。