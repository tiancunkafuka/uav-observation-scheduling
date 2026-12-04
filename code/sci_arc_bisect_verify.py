# -*- coding: utf-8 -*-
"""
sci_arc_bisect_verify.py — 弧证书的稠密采样反查（严谨性自检）。

对每对 (v,a)：在全部干净子区间上按 0.01 m 稠密采样，分块向量化计算 f，
检查：
  1. 任何稠密点的 f 不得低于证书下界 lo - 1e-6（违例 = 事件/分割遗漏 bug）；
  2. 若稠密最小值 < hi（且 hi 由弧上点取得），说明 UB 失真；否则打印
     弧上稠密最小值供对照（v0 最优的对，弧上最小值应 > hi）。
"""
import json
import os
import sys
import time

import numpy as np

import common as cm
from sci_arc_bisect import build_curves, clean_intervals, curve_point
from sci_boundary_arc import slew_at
from sci_cont_sched import DistCache

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

DENSE_H = 0.01   # m
BLOCK = 10000


def dense_f(dc, v0, pts, tgt):
    """分块向量化的 f(v0, pts)（与 fast_dist 同模型：角点可见图 + 直连）。
    角点可见性逐角点向量化（_seg_rect_clearance_many 对 pts 向量化）。"""
    d1 = dc.corner_dists(v0)
    carr = dc.carr
    true = [(xmin, ymin, xmax, ymax)
            for xmin, ymin, xmax, ymax, _h in dc.rects]
    out = np.empty(len(pts))
    for i in range(0, len(pts), BLOCK):
        b = pts[i:i + BLOCK]
        w = np.empty((len(b), len(carr)))
        for k in range(len(carr)):
            ok = np.ones(len(b), dtype=bool)
            for r in true:
                ok &= (cm._seg_rect_clearance_many(carr[k], b, r)
                       >= dc.veh_r - cm.PATH_TOL)
            w[:, k] = np.where(
                ok, np.hypot(b[:, 0] - carr[k, 0], b[:, 1] - carr[k, 1]),
                np.inf)
        via = (d1[None, :] + w).min(axis=1)
        direct = np.hypot(b[:, 0] - v0[0], b[:, 1] - v0[1])
        vm = cm._visible_mask(v0, b, dc.rects, dc.veh_r)
        d = np.minimum(via, np.where(vm, direct, np.inf))
        out[i:i + BLOCK] = d / cm.VEH_SPEED + slew_at(b, tgt)
    return out


def main():
    dc = DistCache()
    cert = json.load(open(os.path.join(RESDIR, "sci_arc_bisect.json"),
                          encoding="utf-8"))
    all_ok = True
    t0 = time.time()
    for a in cm.TARGETS:
        tgt = cm.TARGETS[a]
        curves = build_curves(tgt)
        cl = [clean_intervals(cv, tgt) for cv in curves]
        pts_all = []
        for cid, cv in enumerate(curves):
            for (u0, u1) in cl[cid]:
                n = max(2, int(np.ceil((u1 - u0) / DENSE_H)) + 1)
                for t in np.linspace(u0, u1, n):
                    pts_all.append(curve_point(cv, t))
        pts_all = np.asarray(pts_all)
        print(f"\n{a}: 稠密点 {len(pts_all):,}")
        for vi, v in enumerate(cm.VNAMES):
            v0 = cm.VINIT[vi]
            key = f"{v}-{a}"
            lo, hi = cert[key]["lo"], cert[key]["hi"]
            fvals = dense_f(dc, v0, pts_all, tgt)
            dmin = float(fvals.min())
            viol = int((fvals < lo - 1e-6).sum())
            ok = viol == 0
            all_ok &= ok
            note = ("v0 最优（弧上 min > hi ✓）" if dmin > hi + 1e-6 else
                    f"弧上 min={dmin:.5f} <= hi ✓")
            print(f"  {v}->{a}: lo={lo:.5f} hi={hi:.5f} | 弧上稠密 "
                  f"min={dmin:.5f} | 违例 {viol} | {note} "
                  f"{'✓' if ok else '✗✗✗'}")
    print(f"\n总判定: {'全部通过 ✓' if all_ok else '存在违例 ✗'}"
          f" (用时 {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
