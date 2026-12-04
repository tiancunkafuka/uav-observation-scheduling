# -*- coding: utf-8 -*-
"""
sci_grid_005_mask.py — 全场地可观测掩码构建（R6 同分辨率基线用）。

与竞赛口径同一约定（'xy' 网格）：xs = arange(1.5, 98.5+eps, STEP)，
mask[i,j] = 格点 (xs[j], ys[i]) 对预警可观测。
- STEP=0.05 -> results/q1_grid_{a}_005.npz（1941 x 1941 ≈ 3.77M 格点）
- STEP=0.1  -> results/q1_grid_{a}_v3.npz（v2 掩码经核验仍含 (88,10)->T2
  假阳性，2026-11-25 用当前 common.py 重生成 v3 替代）
用法：python code/sci_grid_005_mask.py [0.05|0.1]
"""
import os
import sys

import numpy as np

import common as cm

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")


def build(a, step, suffix):
    xt, yt, Ht = cm.TARGETS[a]
    xs = np.arange(cm.FIELD[0] + cm.VEH_R,
                   cm.FIELD[1] - cm.VEH_R + 1e-9, step)
    ys = np.arange(cm.FIELD[2] + cm.VEH_R,
                   cm.FIELD[3] - cm.VEH_R + 1e-9, step)
    X, Y = np.meshgrid(xs, ys)
    print(f"  {a}: 网格 {len(xs)} x {len(ys)} = {X.size:,} 格点, 计算中…")
    mask, elev, r = cm.observable(X, Y, xt, yt, Ht)
    out = os.path.join(RESDIR, f"q1_grid_{a}_{suffix}.npz")
    np.savez_compressed(out, xs=xs, ys=ys, mask=mask, r=r, elev=elev)
    print(f"  {a}: 可观测 {int(mask.sum()):,} 格点 "
          f"({mask.sum() * step ** 2:.1f} m^2) -> {out}")
    return mask.sum()


if __name__ == "__main__":
    step = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    suffix = "005" if step == 0.05 else "v3"
    for a in cm.TARGETS:
        build(a, step, suffix)
