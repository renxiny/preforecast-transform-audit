# 深度扩展偏离与运行环境记录

- 协议：`deep-v1`
- 记录日期：2026-11-30
- 适用预注册文件：`fuxian/deep/PREREGISTRATION.md`

本文件记录正式运行前后与原预注册环境、执行方式有关的偏离。以下记录不改变主问题、模型结构、训练预算、变换集合、主终点、BH 校正族或 30 rep 判定规则。

## D-001：计算环境迁移与跨 GPU 数值漂移

原 pilot 在旧机器上完成；正式 13 rep 主实验迁移到新机器执行。

正式 13 rep 运行环境：

- Python：`3.12.0`
- 解释器：`D:\xuexi\yanjiusheng\预印本复现\.venv\Scripts\python.exe`
- PyTorch：`2.11.0+cu128`
- CUDA runtime：`12.8`
- GPU：`NVIDIA GeForce RTX 2070 Super`，8 GB
- 正式结果目录：`fuxian/deep/output/main_deep_v1_r13`
- 13 rep 共 14,040 格，全部 `status=ok`，总耗时 `18,000.6s`
- GPU 峰值分配：单进程最高 `77.0 MB`
- 所有结果格均记录 `device=cuda`

旧 pilot 与新机器正式结果中重叠的 rep 0–4 已做跨设备核对：

- best epoch 一致：5,398 / 5,400 格
- 预测哈希逐位一致：72 / 5,400 格
- MASE Pearson 相关：`0.99999873`
- MASE Spearman 相关：`0.99996356`
- MASE 绝对差中位数：`3.25e-8`
- MASE 绝对差 95% 分位：`1.66e-6`
- 5,388 / 5,400 格 MASE 绝对差不超过 `1e-3`
- 108 组 `(dgp, horizon, model)` 中，107 组的第一名变换一致

结论：CUDA 在不同 GPU/驱动/运行环境下不能保证逐位一致；本次观测到的差异处于数值误差量级，机制排序和科学结论稳定。因此不得把旧 pilot 与新正式结果描述成逐位可复现。

## D-002：GRU 的 CUDA 后端

预注册模型结构不变。Windows/cuDNN 9.19 环境下，两层带 dropout 的 GRU 在解释器退出阶段发生 `0xC0000409` 崩溃。正式运行因此关闭 cuDNN，使用 PyTorch 原生 CUDA RNN 路径。

该偏离不改变：

- GRU 层数、隐藏维度、dropout、损失函数或训练预算；
- direct multi-horizon 输出；
- early stopping 规则；
- GPU 执行方式。

结果中 `device=cuda`，GRU 没有回退到 CPU。由于该后端路径，结果文件中的 `cudnn_enabled=false` 是预期现象。

## D-003：按预注册规则扩展到 30 rep

13 rep 完成后，按 `PREREGISTRATION.md` 的规则检查 6 个确认性效应。以下条件任一成立即扩展：

- MCSE `> 0.05 MASE`
- 95% CI 宽度 `> 0.20 MASE`
- 留一 DGP 检查出现符号反转

实际结果：

- GRU `h=12`：MCSE `0.0773`，CI 宽度 `0.2875`
- GRU `h=24`：MCSE `0.1639`，CI 宽度 `0.6302`
- MLP `h=4`：MCSE `0.0648`，CI 宽度 `0.2413`
- MLP `h=12`：MCSE `0.0935`，CI 宽度 `0.3510`
- MLP `h=24`：MCSE `0.1663`，CI 宽度 `0.6257`
- GRU `h=4`：MCSE `0.04982`，CI 宽度 `0.18595`
- 留一 DGP 检查未出现确认性效应符号反转

因此，按预注册规则扩展到 30 rep。MLP + GRU 两模型的目标规模为：

`18 DGP × 10 transforms × 3 horizons × 2 models × 30 reps = 32,400 格`

13 rep 结果仍作为中间分析保留，不用结果方向重新选择模型、变换或阈值。

## D-004：安全追加 rep 13–29 的执行方式

为避免覆盖已有 13 rep，且避免把旧配置与 30 rep 配置混写：

- 源目录：`fuxian/deep/output/main_deep_v1_r13`
- 扩展目录：`fuxian/deep/output/main_deep_v1_r30`
- 扩展前已对源目录的 SHA256、14,040 格覆盖、36 个分片、所有 status、有限指标、seed 配对和逆变换记录做只读校验；
- 扩展目录复制源结果，仅把 `parallel_config.json` 的 `reps` 从 13 改为 30；
- 运行时已有 rep 0–12 由 `deep_runner.py` 跳过，实际新增为 rep 13–29；
- 源目录不被修改；
- 扩展目录中的 `extension_manifest.json` 记录源目录校验摘要、目标规模、代码文件 SHA256 和追加策略。

本次扩展没有根据 13 rep 的科学结果改动模型结构、超参数、变换集合、数据切分或主分析定义。

## D-005：沿用已知科学异常

13 rep 分析中的极端 MASE 格：

`mlp × trend_break × boxcox × h=24 × rep=5`

已在新机器上用同一 seed 精确重跑两次，预测哈希与保存结果完全一致。该格不是逆变换爆炸、数据损坏或随机不稳定；它是 MLP 在 Box-Cox 变换后对趋势断点序列发生严重外推失败。该异常保留在主结果中，不删除、不按结果替换模型或变换。


## D-006：30 rep 扩展的执行结果与论文定位

- 记录日期：2026-11-30
- 触发事实：13 rep 完成后，`PREREGISTRATION.md` 第 8 节的 30 rep 自动触发条件已满足；其中 6 个确认性效应里有 5 个的 MCSE `> 0.05`，多个 95% CI 宽度 `> 0.20`；留一 DGP 检查未出现确认性效应符号反转。
- 执行状态：D-003 记录的历史事实保持不变。`main_deep_v1_r30` 已按预注册触发规则实际完成，共包含 32,400 格；36 个分片均覆盖 `rep000–rep029`。rep 0–12 与 `main_deep_v1_r13` 对应文件逐字节一致，rep 13–29 为新增训练。
- 逐格结果：32,395 格成功，5 格为 `nonfinite_forecast`，成功率为 99.9846%。所有格均记录 `device=cuda`，拟合阶段均成功，且无重复键；SHA256 清单的 1,369 个条目全部通过校验。
- 失败格：`near_unit_root_99 × boxcox` 的 rep 20 共 4 格（GRU h=4、GRU h=12、MLP h=12、MLP h=24），以及 `random_walk × boxcox × GRU × h=12 × rep=19` 共 1 格。失败原因均为 `nonfinite_after_inverse_transform`，不是训练发散；这些格没有可用的 MASE/sMAPE。
- 闭合审计边界：另有 24 个格出现 `nonfinite_roundtrip_audit`。其中 23 个格的预测及 MASE/sMAPE 仍为有限值，按预注册主定义计为成功；1 个格同时是 Box-Cox 逆变换失败格。问题集中在 `stationary_ar2` rep 18（16 格）和 `near_unit_root_99` rep 20（8 格）的 log/Box-Cox 家族。原因是训练集仅据其最小值确定平移，测试段最小值跌出该平移后的变换定义域；这不是测试集泄漏或拟合失败，但论文必须将其作为变换适用边界披露。
- 科学定位：30 rep 主要降低同一估计量的 Monte Carlo 误差，不新增 DGP、horizon、模型或机制条件。它不是产生“变换匹配机制”这一核心结论的必要条件，但既然预注册触发条件已满足且训练已完成，应作为主分析的精度样本，而不是把 13 rep 结果保留为主结果、再按方向挑选 30 rep。
- 结果稳定性：六个确认性效应方向不变且 BH 校正后仍显著；与 13 rep 相比，六个 95% CI 均收窄，六个 MCSE 均下降。30 rep 没有改变 `quadratic_trend × h=24` 的共同负向反例。
- 报告要求：论文必须报告 5 个失败格及失败原因，不能把并行器 `meta.json` 的 `status=ok`（仅表示分片进程正常退出）写成“所有格均成功”。分析应使用 `status=ok` 且指标有限的成功格，并在主文或附录报告失败率。
- 重新评估条件：只有论文把核心主张改为“精确估计总体平均效应大小”或“所有 DGP/horizon 同向”时，才需要重新论证是否继续扩大 replication 或增加其他模型。
