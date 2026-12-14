# 偏离与差异登记（全程随记）

> **路径说明**：本文件及所有我生成的产物已统一迁入 `fuxian/`；下文出现的 `src/repro_*.py`、`tests/test_repro_protocol.py`、`results/raw/` 等是**迁移前的原始路径**，新旧路径对照见 `fuxian/README.md`。作者仓库文件保持原位未动。

> 预注册 tag：`prereg-v2-tier2`（commit `210cfe2`），在任何实验运行之前提交。
> 作者代码锚点：`e77f306`（2026-06-09）。本文件只登记事实与决策时点，不为救结论改协议。

| 编号 | 发现 | 决策 / 影响 | 决策时点 |
|---|---|---|---|
| D01 | 手册称仓库“无 tag、无 release”；实际本地已有 `v0.0.1`(abd1042)、`v0.0.2`(899eb51) | 仍锚定 v2 发布日前的 HEAD `e77f306`，全程不切分支 | 第1步，运行前 |
| D02 | `pytest tests/ -q` 报 `no tests ran`：3 个测试文件 0 字节，第 4 个是带 `__init__` 的数据校验类，真正的性质测试是 `src/test_inversion_invariant.py` 脚本 | 新增 `tests/test_repro_protocol.py`（3 个 pytest 用例，包装作者的逆变换不变量），不改实验协议；`3 passed` | 第1步，运行前 |
| D03 | 既有 `env_lock.txt` 为 UTF-16LE（PowerShell 写入），Read 工具无法读取 | 用 venv 的 `pip freeze` 重新生成 UTF-8，并追加关键版本/平台/CPU 核数；另存 `blas_info.txt` | 第1步，运行前 |
| D04 | 仓库无 git user 身份，`git commit` 失败 | 仅设置**仓库本地** `user.name/user.email` 为 `Reproduction Author <repro@local>` | 第1步，运行前 |
| D05 | 手册附录的 `python src/run_experiment.py --dgp ... --out ...` 不存在；作者所有入口都把输出硬编码为 `/home/claude/*.csv`，无 CLI | 新增 `src/repro_runner.py` 包装器：直接 import 作者的 `make_dgp`/`FixedTransformEngine`/`mase`/`smape`，模型调用逐字复制 `production_run.bank()`（仅为落盘 AR 选中的 lag/trend 做插桩）。**未改作者文件** | 第4步，运行前 |
| D06 | 预注册写的 seed = `100000 + rep`；作者原规则是 `1000*di + rep` | 实际实现为 `100000 + 1000*di + rep`：保留新 seed 基 100000，同时保留作者“每个 DGP 独立随机流”的结构。决策发生在看到任何新结果之前 | 第4步，运行前 |
| D07 | 作者 LightGBM 调用未传 `random_state`/`deterministic`/`force_row_wise`/`num_threads` | 统一 `OMP_NUM_THREADS=1` 并写入日志；以第5步 parity 检查判定是否需要进一步固定 | 第1/4步 |
| D08 | 作者 `bank()` 按样本内 RMSE 选 AR：lags ∈ (1,2,5)、trend ∈ ("n","c","ct")；手册写 lags {1,2,3,5} / trend {none,const,const+linear} | 照抄作者代码，不照抄手册 | 第2步 |
| D09 | 手册推测切分为固定 `220−24=196`；作者实际每个 h 独立 `series[:-h]/series[-h:]`（h=4→216, h=12→208, h=24→196） | 照抄作者代码 | 第2步 |
| D10 | `stationary_ar2` 实际是 `_ar1(..., φ=0.6)`，不是 AR(2) | 照抄作者代码；在 `protocol_extraction.md` 标注 | 第2步 |
| D11 | `corrected_experiment.py` 依赖仓库中不存在的 `config/experiment_config.json` | 判定为旧轨道，不用于 v2 重跑 | 第2步 |
| D12 | 作者失败格处理是静默 skip（`except: pass` / `continue`），不落盘 | 我的 runner 显式落盘失败格（`fit_success/inverse_success/status`），`MASE=NaN`；这是预注册承诺的有意增强 | 第4步 |
| D13 | 稿中“不对症胜率 34.6%”含 `transform=none` 自比格（必为 False）；作者 notebook 排除该格后报 39.1% | 两个值都报；主终点以稿中口径 34.6% 为准，39.1% 作为作者口径对照 | 第3步 |
| D14 | 稿中 h=24 的 2.678 实为 `stl_detrend`(2.6388) 与 `linear_detrend`(2.7180) 的族均值；3.077 对应 `difference`(3.0768)，`fractional_difference`(3.0768) 几乎相同 | 在 `number_provenance.csv` 注明，建议正文补写配置对应关系 | 第3步 |
| D15 | 冒烟首轮 20 格全部被误标 `inverse_failed:TypeError`：作者 `production_run.smape(a,p)` 只收 2 个参数，runner 误传 3 个 | 修正为 `smape(test, fc)`；重跑冒烟 20/20 `ok`。**这是 runner bug，不是实验口径改变** | 第4步 |
| D16 | 手册主终点③假定“linear_trend 上盲目差分让预测变差”；但作者 `production_grid_final.csv` 中 `linear_trend` 的 `difference` MASE=0.9027 < `none` MASE=1.3326（delta=−0.4299，h=4/12/24 全为负），即**差分反而变好**；notebook 的 Figure 3 只论证 lag-1 ACF 上升，未论证 MASE 变差 | 照实报告方向；我的 R'=30 重跑 delta=−0.5439（CI [−0.602,−0.484]），与作者 v2 产物同号、与手册预期反号。按红线 5 写“无法按手册预期复现该方向”，不改协议 | 第3步/第7步 |
| D17 | 用户执行的正式重跑命令未设置 `OMP_NUM_THREADS=1`，`meta.json` 显示 `OMP_NUM_THREADS: null`；第 5 步 parity 检查是在 OMP=1 下做的 | 记为环境差异。包版本哈希一致、同 seed 两遍 parity 通过；但正式轨道的线程设置与 parity 轨道不同，不能声称两轨道完全同环境 | 第6步核验 |
| D18 | 正式重跑 81,000 格中有 **11 个失败格**（10 个 boxcox 逆变换非有限、1 个 ARIMA 拟合失败），作者为 35,099 格中 1 格 | 全部列于 `fuxian/output/verification_report.md` 与 `derived/failure_cells.csv`，未静默丢弃；失败率 0.0136% vs 作者 0.00285% | 第6步核验 |
| D19 | L1 主终点①方向与排序通过，主终点③按手册预期未通过；L2 通过（Kendall τ=1.0）；L3 仅部分通过（MASE 均值 CI 覆盖作者值，但两个胜率 CI 与 blanket_detrend regret CI 未覆盖作者值） | 按手册三级判定，只写“主终点①②的方向与排序已独立复现”，不写整体 magnitudes replicated；详见 `fuxian/output/FINAL_REPORT.md` | 第7步 |
| D20 | 版本敏感性（换 statsmodels 重跑子集）未执行：会改动当前已锁定的 venv，且用户要求由本人重跑 | 记为未完成检查；其余第 8 步检查（R 收敛、失败格审计、逆变换锚点）已完成 | 第8步 |
