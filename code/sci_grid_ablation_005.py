# -*- coding: utf-8 -*-
"""
sci_grid_ablation_005.py — R6 同分辨率基线：0.05 m 全场地网格臂。

问题（DA M1 / EIC W1）：0.0157 s 的改进是否只是"网格细化 0.1->0.05 m"？
0.1 m 臂（sci_grid_ablation.py）已证：连续解钉 0.1 m = 10.3718，0.1 m
多起点 = 10.3702 → 0.1 m 分辨率内不可达。本脚本补 0.05 m 臂：
  B' 连续最优（10.3545）站位钉 0.05 m 网格 → 值多少？
     若 ≈10.3545 → 改进在 0.05 m 分辨率内可达（弧/连续层的价值 = 压缩 +
     证书，而非离网自由度本身）
     若 ≈10.37 → 离网自由度（亚 0.05 m 掠射点）对改进仍然必要
  C' 0.05 m 网格多起点局部搜索（paper/v0/arc 三起点）→ 0.05 m 网格上
     能找到的最好值（同分辨率下竞赛式搜索能否复现改进）
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
from sci_cont_sched import DistCache, eval_config, CONFIG, PAPER_STATIONS
from sci_boundary_arc import p_arc_single

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
STEP = 0.05
X0 = 1.5

GRIDS = {}
for a in ["T1", "T2", "T3"]:
    d = np.load(os.path.join(RES, f"q1_grid_{a}_005.npz"))
    xs, ys, mask = d["xs"], d["ys"], d["mask"]
    assert np.allclose(np.diff(xs), STEP)
    # 掩码按 'xy' 约定保存：mask[i,j] = 点 (xs[j], ys[i])（与 q1_observable.py
    # 同源）。加载必须用同约定：默认 meshgrid(xs, ys) 即 'xy'。
    # （旧版用 indexing='ij' 会 x/y 对调 —— 2026-11-25 修复，0.1 m 版同病。）
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx[mask], gy[mask]], axis=1)
    GRIDS[a] = (xs, ys, mask, pts)
    print(f"[grid] {a}: {pts.shape[0]:,} 可观测格点 "
          f"(x∈[{xs[0]},{xs[-1]}], step={STEP})")


def snap(s, a):
    """把站位钉到目标 a 的可观测 0.05 m 网格点。"""
    xs, ys, mask, pts = GRIDS[a]
    ix = int(round((s[0] - X0) / STEP))
    iy = int(round((s[1] - X0) / STEP))
    if 0 <= ix < len(xs) and 0 <= iy < len(ys) and mask[iy, ix]:
        return np.array([xs[ix], ys[iy]], float)
    dd = np.hypot(pts[:, 0] - s[0], pts[:, 1] - s[1])
    return pts[int(dd.argmin())].astype(float)


def grid_neighbors(s, a, rad):
    """s 的 5×5 邻域，钉到网格且掩码可观测。"""
    xs, ys, mask, pts = GRIDS[a]
    out = []
    for dx in np.linspace(-rad, rad, 5):
        for dy in np.linspace(-rad, rad, 5):
            if dx == 0 and dy == 0:
                continue
            x, y = s[0] + dx, s[1] + dy
            if not (X0 <= x <= xs[-1] and X0 <= y <= ys[-1]):
                continue
            ix = int(round((x - X0) / STEP))
            iy = int(round((y - X0) / STEP))
            if 0 <= ix < len(xs) and 0 <= iy < len(ys) and mask[iy, ix]:
                out.append(np.array([xs[ix], ys[iy]], float))
    return out


def grid_local_search(stations0, dc, rads=(1.0, 0.4, 0.16, 0.05), iters=2,
                      max_sweeps=30, verbose=False):
    """网格钉扎坐标轮换局部搜索（与 sci_cont_sched.local_search 同骨架）。"""
    stations = {k: snap(np.asarray(v, float), k[1])
                for k, v in stations0.items()}
    keys = sorted(stations)
    best_m, _, _ = eval_config(stations, dc)
    for it in range(iters):
        n_sweep = 0
        improved = True
        while improved and n_sweep < max_sweeps:
            n_sweep += 1
            improved = False
            for key in keys:
                v, a = key
                s0 = stations[key]
                rad = rads[min(it, len(rads) - 1)]
                for s in grid_neighbors(s0, a, rad):
                    stations[key] = s
                    m, _, _ = eval_config(stations, dc)
                    if m < best_m - 1e-12:
                        best_m = m
                        s0 = s
                        improved = True
                        if verbose:
                            print(f"    [{it}] {v}->{a}: "
                                  f"({s0[0]:.2f},{s0[1]:.2f}) -> {best_m:.4f}")
                stations[key] = s0
    return stations, best_m


def main():
    dc = DistCache()

    print("\n" + "=" * 72)
    print("B'. 连续最优（10.3545）站位钉 0.05 m 网格")
    print("=" * 72)
    from sci_cont_sched import local_search as cont_local_search
    starts = {}
    st_p = {k: np.asarray(v, float) for k, v in PAPER_STATIONS.items()}
    st_arc = {}
    for v, seq in CONFIG["tasks"].items():
        v0 = cm.VINIT[cm.VNAMES.index(v)]
        for a in seq:
            p, kinds, argpts = p_arc_single(v0, cm.TARGETS[a])
            if len(argpts):
                st_arc[(v, a)] = np.asarray(argpts[0], float)
    cont_best_m, cont_best_st = np.inf, None
    for name, st in [("paper", st_p), ("arc", st_arc)]:
        m1 = eval_config({k: np.asarray(v, float)
                          for k, v in st.items()}, dc)[0]
        st2, m2 = cont_local_search(st, dc)
        print(f"连续搜索 [{name}]: {m1:.4f} -> {m2:.4f}")
        if m2 < cont_best_m:
            cont_best_m, cont_best_st = m2, st2
    print(f"连续最优: {cont_best_m:.4f} (预期 10.3545)")
    st_snap = {k: snap(v, k[1]) for k, v in cont_best_st.items()}
    m_snap, _, _ = eval_config(st_snap, dc)
    print(f"连续最优站位 → 0.05 m 网格钉扎: {m_snap:.4f} s "
          f"(连续值 {cont_best_m:.4f}, 差 {m_snap - cont_best_m:+.4f} s)")
    for k in sorted(st_snap):
        print(f"  {k[0]}->{k[1]}: 连续 ({cont_best_st[k][0]:.3f},"
              f"{cont_best_st[k][1]:.3f}) → 网格 ({st_snap[k][0]:.2f},"
              f"{st_snap[k][1]:.2f})")

    print("\n" + "=" * 72)
    print("C'. 0.05 m 网格多起点搜索（同分辨率下多起点能否改进）")
    print("=" * 72)
    starts_g = []
    st_paper_g = {k: snap(np.asarray(v, float), k[1])
                  for k, v in PAPER_STATIONS.items()}
    starts_g.append(("paper-grid", st_paper_g))
    st_v0 = {}
    for v, seq in CONFIG["tasks"].items():
        v0 = cm.VINIT[cm.VNAMES.index(v)]
        for a in seq:
            sn = snap(v0.astype(float), a)
            st_v0[(v, a)] = sn
    starts_g.append(("v0-grid", st_v0))
    st_arc_g = {k: snap(v, k[1]) for k, v in st_arc.items()}
    starts_g.append(("arc-grid", st_arc_g))
    best_g, best_gst = np.inf, None
    for name, st in starts_g:
        t0 = time.time()
        st2, m2 = grid_local_search(st, dc, verbose=True)
        m1 = eval_config({k: np.asarray(v, float)
                          for k, v in st.items()}, dc)[0]
        print(f"0.05 m 网格搜索 [{name}]: {m1:.4f} -> {m2:.4f} "
              f"(用时 {time.time() - t0:.0f} s)")
        if m2 < best_g:
            best_g, best_gst = m2, st2
    print(f"\n0.05 m 网格多起点最优: {best_g:.4f} s "
          f"(0.1 m 网格多起点 10.3702, 连续 10.3545)")
    for k in sorted(best_gst):
        print(f"  {k[0]}->{k[1]}: ({best_gst[k][0]:.2f},{best_gst[k][1]:.2f})")

    print("\n" + "=" * 72)
    print("结论（写论文口径）")
    print("=" * 72)
    print(f"分辨率阶梯: 0.1 m 网格 = 10.3702 | 0.05 m 网格 = {best_g:.4f} "
          f"| 连续 = {cont_best_m:.4f}")
    print(f"  B' 钉扎: 连续解 -> 0.05 m = {m_snap:.4f} "
          f"(离网自由度贡献 {m_snap - cont_best_m:+.4f} s)")
    print(f"  C' 搜索: 0.05 m 网格多起点 = {best_g:.4f} "
          f"(网格细化贡献 {10.3702 - best_g:+.4f} s, "
          f"相对连续剩余 {best_g - cont_best_m:+.4f} s)")


if __name__ == "__main__":
    main()
