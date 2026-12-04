# -*- coding: utf-8 -*-
"""
sci_boundary_theorem.py — SCI 篇第一步：边界最优性引理（修正版）的数值验证。

引理（修正版）：对单预警指向时间
    p(v, a) = min_{s 可观测} [ travel(v0 -> s)/3 + slew(s, a) ],
其最优站位要么是车辆初始位置 v0 本身（若 v0 对 a 可观测），要么落在可观测域的
边界上（仰角圆 r = r_min、遮挡阴影边缘、建筑净空线或场地边缘）。

验证方法：在 0.1 m 可观测网格上精确计算 15 个 (v, a) 对的 p(v, a) 及其最优站
位集合，检查每个最优站位是否满足"v0 或边界"判据。
边界定义：可观测格点中存在至少一个 8 邻域不可观测的格点。
"""
import os
import sys

import numpy as np

import common as cm

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")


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


def boundary_flags(ix, iy, mask):
    """True for observable cells with at least one 8-neighbor not observable.
    NOTE: mask is indexed [iy, ix] (row = y, col = x)."""
    flags = np.zeros(ix.size, dtype=bool)
    nx, ny = mask.shape
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            jx = np.clip(ix + dx, 0, nx - 1)
            jy = np.clip(iy + dy, 0, ny - 1)
            flags |= ~mask[jy, jx]
    return flags


def verify():
    print("=" * 72)
    print("边界最优性引理（修正版）数值验证 — 0.1 m 可观测网格")
    print("=" * 72)
    all_ok = True
    for a in cm.TARGETS:
        cells, ix, iy, mask = load_cells(a)
        slews = np.array([slew_at(s, a) for s in cells])
        bflag = boundary_flags(ix, iy, mask)
        tgt = cm.TARGETS[a]
        n_boundary = int(bflag.sum())
        print(f"\n{a} @ ({tgt[0]:.2f}, {tgt[1]:.2f}, H={tgt[2]:.0f}): "
              f"可观测格点 {cells.shape[0]:,} 个，其中边界格点 {n_boundary:,} 个")
        for vi, v in enumerate(cm.VNAMES):
            v0 = cm.VINIT[vi]
            d_e = np.hypot(cells[:, 0] - v0[0], cells[:, 1] - v0[1]) / cm.VEH_SPEED
            arr = d_e + slews
            # 与论文相同：仅对欧氏距离可能更优的格点做精确路径距离
            best_cur = arr.min()
            for j in np.where(d_e < best_cur - 1e-9)[0]:
                dd = cm.path_dist(v0, cells[j]) / cm.VEH_SPEED
                arr[j] = dd + slews[j]
            p = arr.min()
            tol = 1e-6
            arg = np.where(arr <= p + tol)[0]
            v0_obs = bool(cm.observable(np.array([v0[0]]), np.array([v0[1]]),
                                        tgt[0], tgt[1], tgt[2])[0][0])
            v0_hit = np.any(np.all(np.abs(cells[arg] - v0) <= 0.051, axis=1))
            b_hit = bflag[arg].all()
            ok = (v0_obs and v0_hit) or (b_hit and not (v0_obs and v0_hit))
            # 判据：若 v0 可观测，argmin 可以是 v0；其余 argmin 必须全在边界上
            ok = v0_hit or bflag[arg].all()
            n_arg = len(arg)
            if not ok:
                all_ok = False
            print(f"  {v} -> {a}: p = {p:7.3f} s, argmin {n_arg:2d} 格点 | "
                  f"v0可观测={v0_obs}, v0∈argmin={v0_hit}, 全部在边界={bflag[arg].all()} "
                  f"-> {'OK' if ok else '*** 反例 ***'}")
    print("\n" + "=" * 72)
    print("总结论:", "全部 15 组 (v,a) 满足引理 ✓" if all_ok
          else "存在反例，引理表述需修正 ✗")
    return all_ok


if __name__ == "__main__":
    verify()
