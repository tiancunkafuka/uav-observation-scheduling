# -*- coding: utf-8 -*-
"""
sci_inst_multiseed.py — 随机算例多种子稳定性实验（评审二轮 P3）。

对每个规模（S/M/L：10/25/50 车 × 5/10/20 预警）生成 N_SEEDS 个随机
实例（种子 101..），每个实例跑与 Table 4 相同的宽裕区制管线
（greedy 结构池 + 逐结构连续搜索 + LB2/证书口径），汇总：
  最优 makespan 均值 ± 标准差、结构池规模、求解时间分布（中位/四分位）。
输出 results/sci_multiseed_summary.csv + 每实例明细 sci_multiseed_detail.csv。

用法：python sci_inst_multiseed.py [S|M|L|all] [n_seeds]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
from sci_instances import gen_instance
from sci_inst_sched import run_instance

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
SCALES = {
    "S": (10, 5, 6),
    "M": (25, 10, 7),
    "L": (50, 20, 8),
}
DETAIL_CSV = os.path.join(RES, "sci_multiseed_detail.csv")


def load_done():
    """断点续跑：已完成（status==ok）的 (tag, seed) 跳过。"""
    if not os.path.exists(DETAIL_CSV):
        return set()
    try:
        df = pd.read_csv(DETAIL_CSV)
    except Exception:
        return set()
    if df.empty:
        return set()
    return {(r.tag, int(r.seed)) for r in df.itertuples()
            if r.status == "ok"}


def save_detail(rows):
    pd.DataFrame(rows).to_csv(DETAIL_CSV, index=False)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "S"
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    tags = [which] if which != "all" else list(SCALES)
    done = load_done()
    if done:
        print(f"断点续跑：跳过已完成的 {len(done)} 个 (tag,seed)", flush=True)
    rows = []
    if os.path.exists(DETAIL_CSV):
        try:
            rows = pd.read_csv(DETAIL_CSV).to_dict("records")
        except Exception:
            rows = []
    for tag in tags:
        nv, na, nb = SCALES[tag]
        for s in range(101, 101 + n_seeds):
            if (tag, s) in done:
                print(f"[{tag}{s}] 已完成，跳过", flush=True)
                continue
            inst = gen_instance(s, nv, na, nb)
            t0 = time.time()
            try:
                info = run_instance(inst, tag, n_var=4,
                                    ls_iters=2, ls_sweeps=30, cert=False)
                mk = info[0] if isinstance(info, tuple) else info
                status = "ok"
            except Exception as e:
                mk, status = np.nan, f"error:{type(e).__name__}"
            rows.append({"tag": tag, "seed": s, "nv": nv, "na": na,
                         "makespan_s": mk, "status": status,
                         "time_s": time.time() - t0})
            save_detail(rows)  # 每个种子落盘，被杀可续跑
            print(f"[{tag}{s}] makespan={mk} status={status} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        sub = [r for r in rows if r["tag"] == tag and r["status"] == "ok"]
        if sub:
            vals = [r["makespan_s"] for r in sub]
            print(f"[{tag}] n={len(sub)} mean={np.mean(vals):.4f} "
                  f"std={np.std(vals):.4f} min={np.min(vals):.4f} "
                  f"max={np.max(vals):.4f} "
                  f"time_med={np.median([r['time_s'] for r in sub]):.0f}s",
                  flush=True)
    df = pd.DataFrame(rows)
    save_detail(df.to_dict("records"))
    summary = df[df.status == "ok"].groupby("tag").agg(
        n=("makespan_s", "count"),
        mean=("makespan_s", "mean"),
        std=("makespan_s", "std"),
        min=("makespan_s", "min"),
        max=("makespan_s", "max"),
        time_median_s=("time_s", "median"),
    ).round(4)
    summary.to_csv(os.path.join(RES, "sci_multiseed_summary.csv"))
    print(summary.to_string())


if __name__ == "__main__":
    main()
