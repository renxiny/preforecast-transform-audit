# 六个口径逐字抄录（第 2 步产出）

> 只读代码，不改作者实现。锚定 commit `e77f306`（tag `prereg-v2-tier2` 时的本地 HEAD）。
> 所有行号均指本仓库文件。抄错任何一项，后面重跑结果失去意义。

## 口径① 随机种子注入点

**src/production_run.py:101-105**
```
for rep in range(N_REP_TARGET):
    t_rep = time.time()
    for di, name in enumerate(DGPS):
        rng = np.random.default_rng(1000 * di + rep)
        series, meta = make_dgp(name, rng)
```
- 每个 `(dgp 索引 di, rep)` 独立 `np.random.default_rng(1000*di+rep)`；**没有**全局 `np.random.seed`。
- 相同规则出现在 `src/full_experiment.py:110-112`、`:173-175`，`src/analyze_grid.py:52-54`，`src/mediation_and_tests.py:113-116`。
- 诊断 / 校验用的 RNG 是 `np.random.default_rng(0)`（`dgp_balanced.py:159`、`analyze_grid.py:21`）与 `default_rng(1)`（`dgp_balanced.py:171`）；`test_inversion_invariant.py:19` 用 `default_rng(seed)`。
- `src/corrected_experiment.py:19-20` 是**旧/另一条轨道**：`def gen(spec, seed): np.random.seed(seed)`，且依赖不存在的 `config/experiment_config.json`，不属于 v2 生产网格。
- **LightGBM**：`src/production_run.py:52-53` 与 `src/full_experiment.py:58-59`
  ```
  m = lgb.LGBMRegressor(n_estimators=100, num_leaves=15, max_depth=5,
                        learning_rate=0.1, min_child_samples=5, verbose=-1)
  ```
  没有传 `random_state` / `deterministic` / `force_row_wise` / `num_threads`。→ 第 5 步 parity 检查必须重点验证；若不通过，按预注册用 `OMP_NUM_THREADS=1` 并记偏离。
- `ARIMA(2,1,2)`：`production_run.py:78` / `full_experiment.py:88-89` 用 `.fit(method_kwargs={"maxiter": 15})`，无 `random_state`；`UCM` 用 `.fit(disp=False, maxiter=15, method="lbfgs")`（`production_run.py:86-87`）。
- 结论：作者 seed = `1000*di+rep`；我的 seed = `100000+rep` 必须与 di 组合成 `100000+rep` 的独立序列，且保留作者轨道做 parity。

## 口径② 训练/测试切分

**src/production_run.py:106-108**
```
for h in HORIZONS:
    train, test = series[:-h], series[-h:]
    tdict = eng.fit_transform(train, names=TRANSFORMS)
```
- `HORIZONS = (4, 12, 24)`（`production_run.py:27`）；`N = 220, SEASON = 52`（`dgp_balanced.py:22-23`）。
- 每个 h **各自**切分：h=4 → train 216 / test 4；h=12 → 208/12；h=24 → 196/24。不是手册推测的“统一 220−24=196”。
- 测试集只用于打分：`mase(test, fc, train)`（`production_run.py:121`）；`fc` 由 `eng.invert_forecast(fc_t, chain)` 得到，chain 只在 train 上 fit（`transformations_fixed.py:250-283`）。
- 结论：我的重跑必须照抄 `series[:-h] / series[-h:]`，不能改成固定 196。

## 口径③ MASE 分母

**src/production_run.py:35-38**
```
def mase(a, p, tr, m=1):
    a, p, tr = (np.asarray(z, float) for z in (a, p, tr))
    d = np.mean(np.abs(tr[m:] - tr[:-m]))
    return np.mean(np.abs(a - p)) / (d if d > 1e-12 else 1e-12)
```
- 分母 = **原始未变换训练段** `tr` 的一阶差分 MAE（m=1）；`tr` 是调用处的 `train`（`production_run.py:107,121`），不是 `tt`。
- 预测与真值都是**逆变换后的原始尺度**：`test` 是原始序列尾部，`fc` 经 `invert_forecast` 还原（`transformations_fixed.py:338-345`）。
- `sMAPE` 定义见 `production_run.py:40-43`（分母 `<1e-12` 记 0）。
- 结论：满足论文式(4)，不能用变换后序列做分母。

## 口径④ 后悔值定义

**src/full_experiment.py:178-208**（`analyze_grid.py:47-73` 是同一逻辑的独立脚本）
```
g = (df_grid.groupby(["dgp", "rep", "h", "transform"])["MASE"]
     .mean().reset_index())
...
oracle = min(m.values())          # m = transform -> mean MASE, 同一 (dgp,rep,h)
...
recs.append(dict(..., MASE=val, regret=val - oracle))
```
- oracle = 同一 `(dgp, rep, h)` 内、跨 **10 种 transform** 的最小平均 MASE（先按模型平均）；regret = `val - oracle`，**差值，不是比值**。
- 5 个 selector（`full_experiment.py:211-212`）：
  - `none` → `"none"`
  - `blanket_difference` → `"difference"`
  - `blanket_detrend` → `"linear_detrend"`
  - `unit_root_rule` → `unit_root_rule_transform(series[:-min(HORIZONS)])`，即只用 `series[:-4]` 判一次，作用于所有 h（`full_experiment.py:176`）
  - `oos_validation` → 用同一 `(dgp,rep)` 的 **h=4** 最小 MASE 变换，作用于 h=4/12/24（`full_experiment.py:197-203`）
- `unit_root_rule_transform`（`full_experiment.py:139-162`）：
  ```
  adf_p = adfuller(x, autolag="AIC")[1]
  kpss_p = kpss(x, regression="ct", nlags="auto")[1]
  has_unit_root = (adf_p > 0.05) and (kpss_p < 0.05)
  if has_unit_root: return "difference"
  kpss_c = kpss(x, regression="c", nlags="auto")[1]
  if kpss_c < 0.05: return "linear_detrend"
  return "none"
  ```
- 聚合：`sel.groupby("method").agg(mean_regret=("regret","mean"))`，按 mean_regret 升序。作者值 0.370/0.652/0.674/0.847/0.927 是**跨全部 `(dgp,rep,h)` 格的平均 regret**。
- 注意：作者 `selector_results.csv` 只存 `method,MASE,regret`，未存 dgp/rep/h 主键，无法从落盘文件复算逐格 oracle；必须用 `production_grid_final.csv` 复算。

## 口径⑤ 对症映射表（18 行）

逐行抄自 `src/dgp_balanced.py:53-128` 的 `make_dgp()` 返回值 `meta["matched"]`：

| # | DGP | cls | matched transforms | 源码行 |
|---|---|---|---|---|
| 1 | baseline | stationary | ∅ | 53-55 |
| 2 | stationary_ar2 | stationary | ∅（实为 AR(1) φ=0.6，名字叫 ar2） | 57-59 |
| 3 | linear_trend | trend_stationary | linear_detrend, stl_detrend | 61-63 |
| 4 | quadratic_trend | trend_stationary | stl_detrend, linear_detrend | 65-67 |
| 5 | trend_seasonal | trend_stationary | linear_detrend, stl_detrend | 69-71 |
| 6 | random_walk | difference_stat | difference | 74-76 |
| 7 | random_walk_drift | difference_stat | difference | 78-80 |
| 8 | near_unit_root_90 | near_unit_root | difference, linear_detrend | 83-86 |
| 9 | near_unit_root_95 | near_unit_root | difference, linear_detrend | 83-86 |
| 10 | near_unit_root_99 | near_unit_root | difference, linear_detrend | 83-86 |
| 11 | arfima_d20 | fractional | fractional_difference | 89-92 |
| 12 | arfima_d40 | fractional | fractional_difference | 89-92 |
| 13 | seasonal_unit_root | seasonal_unit_root | seasonal_difference | 95-101 |
| 14 | deterministic_seasonal | seasonal_stationary | seasonal_difference | 103-105 |
| 15 | level_break | structural_break | ∅（注释：none/UCM） | 108-111 |
| 16 | trend_break | structural_break | linear_detrend | 113-116 |
| 17 | increasing_variance | heteroscedastic | log, boxcox | 119-122 |
| 18 | multiplicative_variance | heteroscedastic_trend | log, boxcox, linear_detrend | 124-128 |

- **双目标 DGP 的计数方式**（`production_run.py:120`）：
  ```
  matched=(tname in meta["matched"])
  ```
  逐格判断，difference 与 linear_detrend 在 near_unit_root 上**各算一个 matched 格**，不是“任一命中即算一次”、也不是取优。这直接决定 53.8%/34.6%。
- 对照口径（`analyze_grid.py:37-44`）：先取 `transform=="none"` 的 MASE 作基线，按 `(dgp,rep,h,model)` 合并，`beats_none = MASE < none_MASE`；`mb = df[matched].beats_none.mean()`；`mmb = df[(~matched) & (transform!="none")].beats_none.mean()`。→ “胜率”是相对**什么都不做(none)**，不是 matched vs mismatched 直接两两比；主终点“对症 vs 不对症”按两个胜率之差报。

## 口径⑥ 失败格记录方式

- 变换拟合失败：`transformations_fixed.py:262-267`
  ```
  except Exception as e:
      out[name] = (None, [TState("FAILED", msg=str(e))])
  ```
  在 runner 中 `if tt is None: continue`（`production_run.py:110-112`），**不落盘、不进分母**。
- 逆变换异常 / 非有限预测：`production_run.py:114-124`
  ```
  try:
      fc = eng.invert_forecast(fc_t, chain)
      if not np.all(np.isfinite(fc)):
          continue
      rows.append(...)
  except Exception:
      pass
  ```
  → 同样是**静默跳过**，没有 `np.nan` 行。
- 模型拟合失败：`production_run.py:62-93` 每个模型 `try/except pass`，该模型不出现在 `bank()` 返回 dict 中。
- 真实数据轨额外规则（`real_world_validation.py:38-40`）：`if not np.isfinite(m) or m > 50: continue`。
- 作者网格 `production_grid_final.csv` 有 35,099 行 = 18×10×3×5×13 − 1；唯一失败格是 `boxcox` 的 n=3509（见 `results/paired_tests.csv:9`），对应 `none` 基线 n=3510 → 1 格。
- **我的实现必须显式记录失败格**（`fit_success/inverse_success` 字段），而不是静默跳过；这是预注册承诺，记为对作者口径的有意增强、在 DEVIATIONS.md 登记。

## BH 校正族大小

`src/mediation_and_tests.py:43-65`：
```
for tname, sub in m.groupby("transform"):
    if tname == "none": continue
    ...
    wilcoxon(a, b)
out["p_BH"] = multipletests(out["p_raw"].fillna(1), method="fdr_bh")[1]
```
- 配对键：`["dgp","rep","h","model"]`（`:44-46`），即每个 transform 与 `none` 在同格内配对。
- 族大小 = **9 个 p 值**（10 种变换减去 `none`），一次性 BH，不是按 DGP 或 h 分族。
- 作者落盘 `results/paired_tests.csv` 正好 9 行，验证一致。

## 附：模型与超参（写死进配置，不凭记忆）

| 维度 | 作者代码实际值 | 与手册描述的差异 |
|---|---|---|
| 变换 | `production_run.py:28-30` 共 10 种：none, difference, seasonal_difference, fractional_difference, log, boxcox, linear_detrend, stl_detrend, log+difference, log+seasonal_difference | 与“11 项”枚举不自洽，与 2,700 格一致 |
| AR | `production_run.py:64-65` lags ∈ (1,2,5)，trend ∈ ("n","c","ct")，按样本内 RMSE 选优 | 手册写 lags {1,2,3,5}、trend {none,const,const+linear}；实际是 trimmed grid |
| ARIMA | (2,1,2) MLE, maxiter=15 | 一致 |
| ETS | ExponentialSmoothing(trend="add") | 一致 |
| UCM | UnobservedComponents(level="local linear trend"), maxiter=15, lbfgs | 一致 |
| GB | LightGBM 100 trees / 15 leaves / depth 5 / lr 0.1 / min_child_samples 5 / lag 12 | 未传 seed/deterministic（见口径①） |
| 分数差分 | `_estimate_d_gph`：m=√n 个频率，periodogram+1e-12，slope/(-2)；clip d 到 (0.01,0.49)（`transformations_fixed.py:131-157`） | 截断长度 = n（全部训练点） |
| STL | period=52（若 2p≥n 则退化），robust=True；末端斜率 `(trend[-1]-trend[-1-k])/k`, k=min(2p,n-1)（`transformations_fixed.py:208-229`） | 照抄 |
| 输出路径 | 作者全是硬编码 `/home/claude/*.csv`（如 `production_run.py:31-32`），**没有 CLI 参数** | 手册示意 `--dgp --model --out` 不存在；第 4 步需用包装器/配置常量 |
