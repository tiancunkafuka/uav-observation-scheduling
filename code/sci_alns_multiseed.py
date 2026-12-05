# -*- coding: utf-8 -*-
"""ALNS 多种子（基准实例），复用 sci_alns_baseline.run_alns 的同一协议。

用法: python sci_alns_multiseed.py <seed>   # 单种子模式，写 per-seed 文件
      python sci_alns_multiseed.py          # 无参数=顺序跑默认 SEEDS（带断点续跑）
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
from sci_alns_baseline import RESDIR, run_alns, slew_c

SEEDS = [7, 11, 23, 42]


def out_path():
    if len(sys.argv) > 1:
        return os.path.join(RESDIR, "sci_alns_multiseed_%s.json" % sys.argv[1])
    return os.path.join(RESDIR, "sci_alns_multiseed.json")


def setup():
    nv, na = 5, 3
    vehs = {i: np.asarray(cm.VINIT[i], float) for i in range(nv)}
    alert_names = list(cm.TARGETS)
    tgts = {i: np.asarray(cm.TARGETS[alert_names[i]], float) for i in range(na)}
    from sci_boundary_arc import boundary_points
    cands, pmat = {}, np.zeros((nv, na))
    for a in range(na):
        _, _, kept = boundary_points(cm.TARGETS[alert_names[a]])
        pts = np.vstack([p for _, p in kept])
        cands[a] = pts
        for v in range(nv):
            v0 = cm.VINIT[v]
            f = (np.hypot(pts[:, 0] - v0[0], pts[:, 1] - v0[1])
                 / cm.VEH_SPEED + slew_c(pts, tgts[a]))
            pmat[v, a] = f.min()
    return vehs, tgts, cands, pmat, nv, na


def one(seed):
    vehs, tgts, cands, pmat, nv, na = setup()
    # GA 最优结构（与 run_benchmark 相同的额外起点）
    ga_struct = {0: [1], 1: [2], 2: [0], 3: [1], 4: [0, 2]}
    best_m, n_evals, t_el, _ = run_alns(
        None, "benchmark", pmat, cands, cm.B_RECTS, vehs, tgts, nv, na,
        seed=seed, extra_inits=[ga_struct])
    print("[seed %d] ALNS 最优: %.4f s (%d 评估, %.0f s)"
          % (seed, best_m, n_evals, t_el), flush=True)
    return {"seed": seed, "alns_makespan": best_m,
            "n_evals": n_evals, "time_s": t_el}


def main():
    if len(sys.argv) > 1:
        sd = int(sys.argv[1])
        row = one(sd)
        with open(out_path(), "w", encoding="utf-8") as f:
            json.dump(row, f, indent=1)
        print("saved", out_path(), flush=True)
        return
    rows = []
    if os.path.exists(out_path()):
        with open(out_path(), encoding="utf-8") as f:
            rows = json.load(f)
        done = {r["seed"] for r in rows}
        print("resume: already done seeds", sorted(done), flush=True)
    else:
        done = set()
    for sd in SEEDS:
        if sd in done:
            continue
        rows.append(one(sd))
        with open(out_path(), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
    print("saved", out_path(), flush=True)


if __name__ == "__main__":
    main()
