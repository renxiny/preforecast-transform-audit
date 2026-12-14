"""Step-6 verification: check completeness, keys, seeds and failure cells."""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "src"))
from dgp_balanced import DGPS

RAW = sys.argv[1] if len(sys.argv) > 1 else "fuxian/output/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "fuxian/output/verification_report.md"

files = sorted(glob.glob(os.path.join(RAW, "replication_log_rep*.csv")))
frames = [pd.read_csv(f) for f in files]
df = pd.concat(frames, ignore_index=True)
di_map = {name: i for i, name in enumerate(DGPS)}
expected_seed = [100000 + 1000 * di_map[d] + r for d, r in zip(df.dgp, df.rep)]

checks = []
def check(name, value, ok):
    checks.append((name, value, "PASS" if ok else "FAIL"))

check("replication 文件数", len(files), len(files) == 30)
check("rep 编号集合", f"{df.rep.min()}..{df.rep.max()} ({df.rep.nunique()} 个)",
      sorted(df.rep.unique()) == list(range(30)))
check("每 rep 行数", sorted(set(len(f) for f in frames)), all(len(f) == 2700 for f in frames))
check("总行数", len(df), len(df) == 81000)
check("主键重复数", int(df.duplicated(["dgp", "transform", "model", "horizon", "rep", "seed"]).sum()),
      df.duplicated(["dgp", "transform", "model", "horizon", "rep", "seed"]).sum() == 0)
check("DGP 数", df.dgp.nunique(), df.dgp.nunique() == 18)
check("变换数", df["transform"].nunique(), df["transform"].nunique() == 10)
check("模型数", df.model.nunique(), df.model.nunique() == 5)
check("步长数", df.horizon.nunique(), sorted(df.horizon.unique()) == [4, 12, 24])
check("seed 规则不符数", int((df.seed.values != np.array(expected_seed)).sum()),
      (df.seed.values == np.array(expected_seed)).all())
check("包版本哈希种类", df.pkg_versions_hash.nunique(), df.pkg_versions_hash.nunique() == 1)
check("status=ok 行数", int((df.status == "ok").sum()), (df.status == "ok").sum() > 0)
check("失败格数", int((df.status != "ok").sum()), True)
ok = df[df.status == "ok"]
check("ok 行 MASE 非有限数", int((~np.isfinite(ok.MASE)).sum()),
      np.isfinite(ok.MASE).all())
check("ok 行 sMAPE 非有限数", int((~np.isfinite(ok.sMAPE)).sum()),
      np.isfinite(ok.sMAPE).all())
check("非 ok 行 MASE 非 NaN 数", int(df.loc[df.status != "ok", "MASE"].notna().sum()),
      df.loc[df.status != "ok", "MASE"].isna().all())

fail = df[df.status != "ok"].groupby(
    ["status", "dgp", "transform", "model", "horizon"]).size().reset_index(name="n")
fail = fail.sort_values("n", ascending=False)

by_dgp = df.groupby("dgp").size()
by_transform = df.groupby("transform").size()
by_model = df.groupby("model").size()
by_h = df.groupby("horizon").size()

lines = ["# 第 6 步：重跑产物核验报告", "",
         f"核验目录：`{RAW}`",
         f"核验时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}", "",
         "## 检查清单", "", "| 检查项 | 实测值 | 结果 |", "|---|---|---|"]
lines += [f"| {n} | {v} | {s} |" for n, v, s in checks]
lines += ["", "## 平衡性", "",
          "| 维度 | 每组行数 | 组数 |", "|---|---:|---:|",
          f"| dgp | {by_dgp.min()}–{by_dgp.max()} | {len(by_dgp)} |",
          f"| transform | {by_transform.min()}–{by_transform.max()} | {len(by_transform)} |",
          f"| model | {by_model.min()}–{by_model.max()} | {len(by_model)} |",
          f"| horizon | {by_h.min()}–{by_h.max()} | {len(by_h)} |",
          "", "## 失败格明细（全部列出）", ""]
if len(fail):
    lines += ["| status | dgp | transform | model | horizon | n |", "|---|---|---|---|---:|---:|"]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in fail.itertuples(index=False)]
else:
    lines.append("无失败格。")

status = "全部通过" if all(s == "PASS" for _, _, s in checks) else "存在 FAIL，请检查"
lines += ["", f"**结论：{status}**"]
open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(f"{s}: {n} = {v}" for n, v, s in checks))
print(f"\nreport -> {OUT}")
