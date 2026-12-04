# -*- coding: utf-8 -*-
"""
sci_cutlocus_check.py — 边界引理 4 个反例点的性质诊断。

对每个反例 (v,a)：找出 argmin 站位 s*，检验
  (1) s* 到可观测域边界的最近距离（网格测度）；
  (2) s* 是否位于路径距离函数的割迹上 —— 即从 v0 到 s* 存在两条经由不同
      建筑角点的最短路径（路径分叉点）。
"""
import os
import sys

import numpy as np

import common as cm

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

CASES = [("V4", "T1"), ("V2", "T2"), ("V4", "T2"), ("V3", "T3")]


def load_cells(a):
    g = np.load(os.path.join(RESDIR, f"q1_grid_{a}.npz"))
    xs, ys, mask = g["xs"], g["ys"], g["mask"]
    iy, ix = np.where(mask)
    return np.stack([xs[ix], ys[iy]], axis=1), ix, iy, mask


def slew_at(s, a):
    tgt = cm.TARGETS[a]
    r = np.hypot(tgt[0] - s[0], tgt[1] - s[1])
    az = np.mod(np.rad2deg(np.arctan2(tgt[1] - s[1], tgt[0] - s[0])), 360.0)
    pan = min(az, 360.0 - az)
    elev = np.rad2deg(np.arctan2(tgt[2] - cm.CAM_H, r))
    return max(pan, abs(elev)) / cm.GIMBAL_OMEGA


def corner_dists_from(v0):
    """v0 到每个角点弧采样节点的最短路径距离（Dijkstra on corner graph）。"""
    import heapq
    rects = cm.B_RECTS
    corners, W = cm._corner_graph(rects, cm.VEH_R)
    carr = np.asarray(corners, dtype=float)
    vp = cm._visible_mask(v0, carr, rects, cm.VEH_R)
    nc = len(corners)
    dist = [float("inf")] * nc
    hq = []
    for j in range(nc):
        if vp[j]:
            w = float(np.hypot(carr[j, 0] - v0[0], carr[j, 1] - v0[1]))
            dist[j] = w
            heapq.heappush(hq, (w, j))
    while hq:
        du, u = heapq.heappop(hq)
        if du > dist[u]:
            continue
        for v in range(nc):
            w = W[u, v]
            if np.isfinite(w) and du + w < dist[v] - 1e-9:
                dist[v] = du + w
                heapq.heappush(hq, (dist[v], v))
    return carr, np.array(dist)


def main():
    for v, a in CASES:
        v0 = cm.VINIT[cm.VNAMES.index(v)]
        cells, ix, iy, mask = load_cells(a)
        slews = np.array([slew_at(s, a) for s in cells])
        d_e = np.hypot(cells[:, 0] - v0[0], cells[:, 1] - v0[1]) / cm.VEH_SPEED
        arr = d_e + slews
        best = arr.min()
        for j in np.where(d_e < best - 1e-9)[0]:
            arr[j] = cm.path_dist(v0, cells[j]) / cm.VEH_SPEED + slews[j]
        j = int(np.argmin(arr))
        s_star = cells[j]
        p = arr[j]
        print(f"\n{'='*66}\n{v} -> {a}: argmin = ({s_star[0]:.2f}, "
              f"{s_star[1]:.2f})  p = {p:.4f} s")

        # (1) 到可观测域边界的最近网格距离
        bflag = np.zeros(ix.size, dtype=bool)
        nx, ny = mask.shape
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                jx = np.clip(ix + dx, 0, nx - 1)
                jy = np.clip(iy + dy, 0, ny - 1)
                bflag |= ~mask[jx, jy]
        d_bound = np.hypot(cells[:, 0] - s_star[0],
                           cells[:, 1] - s_star[1])[~bflag].min()
        print(f"  到边界最近格点距离: {d_bound:.2f} m "
              f"（> 0.15 即严格内部点）")

        # (2) 割迹检验：经不同角点的最短路径
        carr, cd = corner_dists_from(v0)
        via = np.hypot(carr[:, 0] - s_star[0], carr[:, 1] - s_star[1]) + cd
        vmask = cm._visible_mask(s_star, carr, cm.B_RECTS, cm.VEH_R)
        via[~vmask] = np.inf
        best_via = via.min()
        tol = 0.05
        close = np.where(via <= best_via + tol)[0]
        n_paths = len(close)
        distinct = len({tuple(np.round(carr[k], 1)) for k in close})
        d_straight = (np.hypot(s_star[0] - v0[0], s_star[1] - v0[1])
                      if cm._visible(v0, s_star, cm.B_RECTS, cm.VEH_R)
                      else np.inf)
        print(f"  最短路径距离 = {cm.path_dist(v0, s_star):.3f} m | "
              f"直线可见距离 = {d_straight:.3f} m")
        print(f"  经角点最短路径: {best_via:.3f} m，{n_paths} 条 0.05m 容差内"
              f"（去重 {distinct} 条）-> "
              f"{'割迹点（多路径分叉）' if distinct >= 2 else '单路径'}")
        # 3) 路径距离是否 > 直线距离（绕行）
        if np.isfinite(d_straight):
            detour = cm.path_dist(v0, s_star) - d_straight
            print(f"  绕行量: {detour:.3f} m")
        else:
            print(f"  直线不可行（必须绕行）")


if __name__ == "__main__":
    main()
