# -*- coding: utf-8 -*-
"""
sci_grid_ablation.py — R6 同分辨率基线（评审修改项）

问题：10.3545（弧+连续+多起点）比竞赛 0.1 m 网格证书 10.3702 好 0.0157 s，
其中多少来自"多起点逃出盆地"，多少来自"网格细化/掠射点自由"？
评审要求分离方法贡献与网格细化贡献。

设计（全部用现成缓存，不重建掩码）：
  A. 竞赛口径交叉验证：论文最优站位(10.3702)钉到 0.1 m 网格 → 应复现 10.3702
  B. 决定性测试：10.3545 连续解站位钉到 0.1 m 网格 → 值多少？
     若 ≈10.3702 → 改进依赖网格外掠射点（网格细化贡献）
     若 ≈10.3545 → 改进在 0.1 m 分辨率内可达（竞赛搜索漏解）
  C. 0.1 m 网格多起点局部搜索（论文/v0/弧argmin 三起点钉网格）→ 网格上能
     找到的最好值（同分辨率下多起点能否改进）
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
STEP = 0.1
X0 = 1.5          # 网格起点（= 车辆半径净空）

GRIDS = {}
for a in ["T1", "T2", "T3"]:
    # v3 = 2026-11-25 用当前 common.py 重生成（v2 经核验仍含 (88,10)→T2
    # 假阳性；v2 作废）。
    d = np.load(os.path.join(RES, f"q1_grid_{a}_v3.npz"))
    xs, ys, mask = d["xs"], d["ys"], d["mask"]
    assert np.allclose(np.diff(xs), STEP)
    # 'xy' 约定（与 q1_observable.py 同源）：mask[i,j] = 点 (xs[j], ys[i])。
    # 旧版 indexing='ij' 会 x/y 对调 —— 2026-11-25 修复。
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx[mask], gy[mask]], axis=1)
    GRIDS[a] = (xs, ys, mask, pts)
    print(f"[grid] {a}: {pts.shape[0]} 可观测格点 "
          f"(x∈[{xs[0]},{xs[-1]}], step={STEP})")


def snap(s, a):
    """把站位钉到目标 a 的可观测 0.1 m 网格点（竞赛口径掩码）。"""
    xs, ys, mask, pts = GRIDS[a]
    ix = int(round((s[0] - X0) / STEP))
    iy = int(round((s[1] - X0) / STEP))
    if 0 <= ix < len(xs) and 0 <= iy < len(ys) and mask[iy, ix]:
        return np.array([xs[ix], ys[iy]], float)
    d = np.hypot(pts[:, 0] - s[0], pts[:, 1] - s[1])
    return pts[int(d.argmin())].astype(float)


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


def grid_local_search(stations0, dc, rads=(1.0, 0.4, 0.16, 0.1), iters=2,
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
    print("A. 交叉验证：论文最优站位钉 0.1 m 网格")
    print("=" * 72)
    st_paper = {k: snap(np.asarray(v, float), k[1])
                for k, v in PAPER_STATIONS.items()}
    m0, _, _ = eval_config(st_paper, dc)
    print(f"论文站位 → 网格钉扎: {m0:.4f} s (原值 10.3702)")

    print("\n" + "=" * 72)
    print("B. 决定性测试：10.3545 连续解站位钉 0.1 m 网格")
    print("=" * 72)
    # 连续多起点搜索复现 10.3545 并输出最优站位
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
    print(f"连续最优站位 → 网格钉扎: {m_snap:.4f} s "
          f"(连续值 {cont_best_m:.4f}, 差 {m_snap - cont_best_m:+.4f} s)")
    for k in sorted(st_snap):
        print(f"  {k[0]}->{k[1]}: 连续 ({cont_best_st[k][0]:.3f},"
              f"{cont_best_st[k][1]:.3f}) → 网格 ({st_snap[k][0]:.2f},"
              f"{st_snap[k][1]:.2f})")

    print("\n" + "=" * 72)
    print("C. 0.1 m 网格多起点搜索（同分辨率下多起点能否改进）")
    print("=" * 72)
    starts_g = [("paper-grid", st_paper)]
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
        st2, m2 = grid_local_search(st, dc)
        m1 = eval_config({k: np.asarray(v, float)
                          for k, v in st.items()}, dc)[0]
        print(f"网格搜索 [{name}]: {m1:.4f} -> {m2:.4f} "
              f"(用时 {time.time() - t0:.0f} s)")
        if m2 < best_g:
            best_g, best_gst = m2, st2
    print(f"\n0.1 m 网格多起点最优: {best_g:.4f} s "
          f"(竞赛证书 10.3702, 连续 10.3545)")
    for k in sorted(best_gst):
        print(f"  {k[0]}->{k[1]}: ({best_gst[k][0]:.2f},{best_gst[k][1]:.2f})")

    print("\n" + "=" * 72)
    print("结论（写论文口径）")
    print("=" * 72)
    print(f"改进分解: 10.3702 - 10.3545 = 0.0157 s")
    print(f"  B 测试: 连续解钉 0.1 m 网格 = {m_snap:.4f} s "
          f"(网格外自由度贡献 {m_snap - cont_best_m:+.4f} s)")
    print(f"  C 测试: 0.1 m 网格多起点 = {best_g:.4f} s "
          f"(同分辨率多起点贡献 {10.3702 - best_g:+.4f} s)")


if __name__ == "__main__":
    main()
