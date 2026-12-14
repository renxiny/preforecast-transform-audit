# 预注册：深度模型中的“变换收益–DGP 匹配”机制

> 版本：deep-v1，冻结日期 2026-11-28。  
> 本文件必须在任何深度模型正式运行之前冻结；烟测和 pilot 只能检验工程稳定性，不能用于改动主终点、模型结构、训练预算或 Go/No-Go 阈值。  
> 作者代码锚点：`src/dgp_balanced.py`、`src/transformations_fixed.py`、`src/production_run.py`。本扩展不修改这三处作者代码。
>
> 冻结前一致性修正（2026-11-28，尚无任何深度模型结果）：核验现有经典银行 30 rep 原始结果后，将主实验随机轨道统一为经典结果实际使用的 `100000 + 1000*dgp_index + rep`；作者轨道降为 parity/稳健性检查。另补充 early-stopping 内部标准化和初始化稳定性辅助实验的冻结规则；并记录 Windows/cuDNN 9.19 下 2 层 dropout GRU 的解释器退出崩溃及不改变模型结构的原生 CUDA RNN 后端修正。

## 1. 主问题

在作者原有浅层模型银行之外，加入两个容量更高、归纳偏置不同的深度模型：

| 模型 | 时序归纳偏置 | 作用 |
|---|---|---|
| MLP | 无显式时序结构；把 52 步窗口展平 | 低归纳偏置对照 |
| GRU | 序列递归；在窗口内部维护隐藏状态 | 主要深度模型 |

核心问题不是“深度模型是否平均更好”，而是：

> 在 MLP 与 GRU 下，“对症变换优于不对症变换”的方向是否仍成立，以及收益是否仍随 DGP 类别和预测步长变化？

本扩展不把 MLP/GRU 与作者的 AR/ARIMA/ETS/UCM/LightGBM 合并成一个总排名；经典模型结果作为独立参照。

## 2. 固定数据与切分

- 使用作者 `make_dgp(name, rng)`；18 个 DGP 的顺序和定义不改。
- 主实验使用新 DGP 随机轨道 `100000 + 1000 * dgp_index + rep`，其中 `dgp_index` 固定取该 DGP 在 `DGPS` 中的目录序号，不随子集筛选而改变。该轨道与现有经典模型银行 30 rep 原始结果完全一致，因此可在相同 `(dgp, rep, h)` 上做真正的配对比较。作者轨道 `1000 * dgp_index + rep` 只用于作者 parity/后续稳健性检查，不进入深度主实验。
- 每个 `(dgp, rep, h)` 独立执行 `train = series[:-h]`、`test = series[-h:]`。
- 变换只使用 `train` 拟合；`test` 不参与变换拟合、标准化、窗口构造、训练、early stopping 或模型选择。
- 变换集合冻结为作者 10 种：`none, difference, seasonal_difference, fractional_difference, log, boxcox, linear_detrend, stl_detrend, log+difference, log+seasonal_difference`。
- 主 horizon：`4, 12, 24`；主 replication：`0..12`（13 个）；pilot 使用同一前缀 `0..4`。
- lookback 固定为 `L=52`，不按 DGP、变换或 horizon 调整。

## 3. 深度模型输入与输出

对每个变换后的训练序列 `z`：

1. 只用训练段计算 `mu = mean(z)`、`sd = std(z)`；`sd <= 1e-12` 记为该格失败。
2. 标准化 `z_std = (z - mu) / sd`。
3. 仅在 `z_std` 上构造监督窗口：
   - 输入：过去 `L` 步；
   - 输出：未来连续 `h` 步；
   - 第 `i` 个窗口为 `X_i = z_std[i:i+L]`、`Y_i = z_std[i+L:i+L+h]`。
4. 模型一次输出 `h` 个值，即 direct multi-horizon；禁止递归滚动。
5. 预测先反标准化 `fc_transformed = fc_std * sd + mu`，再调用 `FixedTransformEngine.invert_forecast` 回到原始尺度。

## 4. 固定网络结构与训练预算

每个模型内部，所有变换共用完全相同的结构、优化器和预算；不对单个变换调参。MLP 与 GRU 因归纳偏置不同而结构不同，但共享初始化规则、优化器、损失函数、epoch 上限和 early-stopping 规则。

### MLP

- 输入：长度 52 的一维窗口。
- `Linear(52,128) -> GELU -> Dropout(0.1) -> Linear(128,64) -> GELU -> Dropout(0.1) -> Linear(64,h)`。

### GRU

- 输入：形状 `(52,1)`。
- `GRU(input_size=1, hidden_size=64, num_layers=2, dropout=0.1, batch_first=True)`。
- 取最后隐藏状态后接 `Linear(64,64) -> GELU -> Linear(64,h)`。

说明：GRU 的“有状态”仅指窗口内部递归；不跨 batch、不跨样本保留隐藏状态，避免让样本顺序成为额外信息。

### 共同训练规则

- 损失函数：MSE。
- 优化器：Adam，学习率 `1e-3`，weight decay `1e-4`。
- batch size：32。
- 最大 epoch：100；最少 epoch：5；patience：10；最小改进：`1e-6`。
- 梯度裁剪：global norm `1.0`。
- 无学习率调度器。
- 验证损失与 early stopping 指标均为标准化变换尺度上的 MSE。
- early stopping 选中最佳 epoch 后，用同一初始化 seed 在全训练窗口上重训相同 epoch 数，再预测测试末端。允许因验证集而少用一段训练窗口仅发生在 early-stopping 阶段；最终拟合使用全部训练窗口，且从不使用测试集。
- 同一 `(dgp, rep, h, model)` 下，所有 transform 使用同一个初始化 seed；seed 由 `(dgp_seed, h, model, lookback, protocol_version)` 稳定哈希得到，不含 transform 名。
- PyTorch 开启确定性算法并固定 batch 顺序生成器；同一 seed 重跑应给出相同的科学字段和预测哈希。同 seed 重跑只验证计算可复现性，**不构成初始化稳定性证据**。
- CUDA 上的 GRU 运行禁用 cuDNN，改走 PyTorch 原生 CUDA RNN 路径。这是针对本机 cuDNN 9.19 在 2 层 dropout GRU 训练结束后解释器退出崩溃（Windows `0xC0000409`）的同构修复：2 层 GRU、hidden size 64 和 dropout 0.1 均不改变，模型仍在 GPU 上训练；`meta.json` 记录 `cudnn_enabled=false`。MLP 路径不受该后端选择影响。
- 主实验每格只使用一个初始化 seed（`init_offset=0`）。初始化敏感性由第 8 节单列的辅助实验估计，不并入 6 个确认性检验。

## 5. 时间顺序验证与防泄漏

设总窗口数为 `W`，验证比例为 20%。令：

- `n_val = ceil(0.20 * W)`；
- 首个验证窗口 origin `v0 = W - n_val`；
- early-stopping 阶段的训练窗口仅取 origin `0..v0-h`；
- 验证窗口取 origin `v0..W-1`。

最后一个 early-stopping 训练窗口的 origin 为 `v0-h`，其目标结束位置为 `v0-h+L+h-1 = v0+L-1`；第一个验证窗口的目标从 `v0+L` 开始。因此训练目标与验证目标完全不重叠，验证目标紧接训练目标之后，不额外保留空白间隔；这不是“跳过 h-1 个窗口”的 purge。若可用训练窗口少于 20 或验证窗口少于 5，该格记为失败，不自动改变 lookback、验证比例或 horizon。

early-stopping 阶段用于标准化的均值和标准差也只由拟合目标跨度 `z[0 : v0+L]` 计算，不包含任何验证目标值；最终重训时再按第 3 节规则使用全部训练段重新计算标准化参数。这样验证目标既不能进入损失，也不能通过标准化统计量影响 epoch 选择。

测试尾段只允许在模型完成拟合后用于：
- 计算 MASE / sMAPE；
- 数值逆变换审计（`forward_with_state -> invert_forecast`）；
- 记录失败原因。

上述审计结果不得用于选择 transform、模型或 epoch。

## 6. 主终点与统计口径

主指标：原始尺度 MASE，分母与作者实现完全一致，即原始训练段一阶差分 MAE。sMAPE 为次指标。

对每个 `(dgp, rep, h, model)`：

- `none` 是共同参照；
- 单变换效应：`delta_t = MASE_t - MASE_none`，负值表示该变换优于 none；
- 对每个 DGP 分别计算 matched 组与 mismatched 组（排除 none）的平均 `delta`；
- DGP 级主对比：`effect_d = mean(delta_mismatched) - mean(delta_matched)`，正值表示 matched 变换相对更好；
- 胜率另报：matched 组中 `MASE_t < MASE_none` 的比例，与 mismatched 组同口径比例。

确认性检验族固定为 `2 个模型 × 3 个 horizon = 6` 个检验。主对比只使用 `matched` 集合非空的 DGP；按作者元数据共 15 个（`baseline`、`stationary_ar2`、`level_break` 没有 matched 变换，不进入 matched-vs-mismatched 对比，但仍进入失败率、排序和描述性统计）。每个检验使用 15 个 DGP × 13 个 rep 的配对单元；95% CI 按 DGP 分层、在 DGP 内对 rep 做 bootstrap（10,000 次），每个 DGP 等权。双侧 bootstrap p 值按零落在 bootstrap 分布两侧的概率计算，并加 `1/(B+1)` 平滑；BH 校正族大小固定为 6。

按 DGP 类别分层的 `2 × 3 × 9 = 54` 个效应单独作为探索性/分层报告（作者元数据中有匹配变换的 9 个类别），使用另一个 BH 族，不得和 6 个确认性检验混成一个 p 值族。所有分层结果都报告，不允许只报 pooled mean。

深度模型与经典模型银行另作配对描述性比较：在相同 `(dgp, rep, h, transform)` 上同时报告深度 MASE 减经典银行“逐格最优模型 MASE”以及减“经典银行平均 MASE”的差值。前者是事后 oracle 参照，必须明确标注，不能当作可用模型；后者反映银行平均表现。该比较不与 matched-vs-mismatched 的确认性 p 值族合并。

## 7. 失败格与完整性

- 每个预期格必须落盘；失败格保留 `status`、`failure_reason`、`fit_success=0`、`MASE=NaN`。
- 失败格不静默删除；主分析报告成功率和失败率。
- transform 拟合失败、非有限变换、短窗口、训练失败、非有限预测、逆变换失败分别编码。
- 若某格 `MASE` 或 `sMAPE` 非有限，不得进入均值但不改变分母；必须在失败率中保留。
- 所有原始结果按 replication 分文件，最终附 `SHA256SUMS`。

## 8. 分阶段 Go/No-Go

### 阶段 1：烟测

矩阵：2 DGP（`linear_trend`, `random_walk`）× 10 transform × 2 model × h=4 × 1 rep，共 40 格。

必须全部满足才进入 pilot：

1. 40/40 格有状态记录，无静默丢失；
2. 所有成功格输出形状为 `(h,)`、MASE/sMAPE 有限，无 NaN/Inf；
3. 变换闭合审计的归一化最大绝对误差 `<= 1e-5`（该阈值在正式烟测前冻结；预烟测工程校准在 2 个代表性 DGP × 10 个变换上观测到最大约 `3.0e-15`，但未据此放宽正式阈值）；
4. 单元测试证明验证目标与训练目标不重叠，且测试值不进入拟合；
5. 同一 seed 重跑两次，MASE、sMAPE 和预测哈希一致或数值差 `<= 1e-8`；
6. 记录单格耗时、GPU 显存和总预计时间；
7. 若使用 GPU，确认 `torch.cuda.is_available()` 且实际张量在 GPU 上。

### 阶段 2：Pilot

矩阵：18 DGP × 10 transform × 2 model × 3 horizon × 5 rep = 5,400 格。

通过标准（预先写死）：

- 成功格比例 `>= 95%`；
- 每个失败格都有非空 `failure_reason`；
- 闭合审计全部在容差内；
- 同 seed 重跑的科学字段稳定；
- 预计 13-rep、两模型全量 `14,040` 格可在 24 小时内完成；
- 实际 GPU 显存峰值 `< 7 GB`（本机 RTX 3070 Laptop 8 GB）。

若任一项不满足，标记 No-Go，只优化工程实现或缩小探索范围；不得为了“跑全量”改模型/变换配对规则。

### 阶段 3：主实验

13 rep、MLP + GRU，共 14,040 格。TCN 不在本次承诺内；只有主实验稳定后才另立预注册。

### 初始化稳定性辅助实验（非确认性）

为区分“同 seed 计算可复现”与“初始化不敏感”，主实验完成后另跑一个冻结的辅助矩阵：3 个代表性 DGP（`baseline` 无 matched、`linear_trend` 匹配 `linear_detrend`、`arfima_d40` 匹配 `fractional_difference`）× 10 transform × 2 model × 3 horizon × rep `0..4` × 初始化偏移 `{0,1,2}`，共 2,700 格；其中 offset 0 复用主实验，实际新增 1,800 格。

每个初始化偏移都保持同一 DGP 序列和同一 transform 配对，只改变模型初始化与训练 shuffle。报告每个 `(dgp,h,model,transform)` 的 MASE 均值、跨初始化标准差、极差和变异系数，以及每个 `(dgp,h,model)` 的 transform 排名/主效应在不同初始化下的符号与 Kendall τ。该实验仅作稳健性描述，不进入 6 个确认性 p 值族，也不因结果好看与否改变主结论。

### 30 rep 扩展规则

13 rep 完成后，仅当以下任一条件成立才扩展到 30 rep：

- 6 个确认性效应的 Monte Carlo 标准误 `> 0.05 MASE`；
- 某个确认性效应的 95% CI 宽度 `> 0.20 MASE`；
- 按 DGP 留一法检查时，确认性效应符号发生变化。

否则不扩展；报告 13 rep 的完整异质性结果，不用扩大样本量掩盖不稳定机制。

## 9. 真实数据边界

真实数据单独报告，不与合成 DGP 合并总排名：

1. 作者原真实数据复现：9 个序列、作者 holdout、作者 5 模型；
2. 深度模型真实数据扩展：同一 9 个序列、同一 holdout、MLP/GRU；
3. 若使用 `tmp/` 中更多序列，必须另立 rolling-origin 协议并单独报告，不能混入主复现。

## 10. 冻结声明

本协议运行前冻结以下内容：模型清单、lookback、网络结构、损失函数、验证切分、early stopping、训练预算、主终点、失败处理、BH 族和 30-rep 判定规则。任何偏离写入 `fuxian/deep/DEVIATIONS.md`，并记录发生时间与原因。


