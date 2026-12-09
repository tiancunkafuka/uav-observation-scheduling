# -*- coding: utf-8 -*-
"""
sci_benchmark_lb2.py — 基准实例全局链覆盖下界 LB2(修复后代码)。

2026-12-09:仓库中旧 benchmark_lb.json 含 τ_min 方位角 bug 修复前的
LB2 = 8.514(无效)。本脚本用修复后的 alert_stats/lb2_solve 重算并
覆写 results/benchmark_lb.json。论文值:LB2 = 8.0020。
"""
import json
import os
import time

import numpy as np

import common as cm
import sci_lb2 as lb2m

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")


def benchmark_inst():
    """按 alert_stats 的输入格式构造基准实例(5 车、3 目标、5 建筑)。"""
    rects = np.array(cm.B_RECTS, dtype=float)  # [[xmin,ymin,xmax,ymax,h],...]
    return {
        "seed": "benchmark",
        "buildings": rects.tolist(),
        "vehicles": [tuple(v) for v in cm.VINIT],
        "targets": [tuple(v) for v in cm.TARGETS.values()],
    }


def main():
    inst = benchmark_inst()
    nv, na = len(inst["vehicles"]), len(inst["targets"])
    print(f"基准实例: {nv} 车 × {na} 预警", flush=True)
    t0 = time.time()
    stats, pmin, rects, vehs, tgts = lb2m.alert_stats(inst)
    lb2, link, chains = lb2m.lb2_solve(inst, stats, pmin, nv, na,
                                       time_limit=60.0)
    lb1 = float(max(s["q"] for s in stats))
    out = {"lb1": round(lb1, 4), "lb2": round(lb2, 4),
           "chains": chains,
           "note": "recomputed with corrected tau_min (2026-12-09)"}
    with open(os.path.join(RESDIR, "benchmark_lb.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"LB1 = {lb1:.4f} | LB2 = {lb2:.4f} | 链 {sorted(chains)} | "
          f"{time.time() - t0:.1f} s")
    print("写入 results/benchmark_lb.json")


if __name__ == "__main__":
    main()
