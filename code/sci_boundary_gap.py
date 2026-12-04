# -*- coding: utf-8 -*-
"""
sci_boundary_gap.py — 边界原语完整性检验。

反问题验证：0.1 m 网格上的边界格点（可观测且 8 邻域存在不可观测格点）应全部
落在弧边界点集附近。若 max gap 显著大于理论值（~0.1 m：格点中心到真边界的
0.07 m + 弧采样间距 0.025 m），说明边界原语有缺失类型。

输出每预警的 max/min/分位 gap 及最大 gap 的格点位置（供缺失类型诊断）。
"""
import os
import sys

import numpy as np

import common as cm
from sci_boundary_arc import boundary_points

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")


def grid_boundary_cells(a):
    g = np.load(os.path.join(RESDIR, f"q1_grid_{a}.npz"))
    xs, ys, mask = g["xs"], g["ys"], g["mask"]
    iy, ix = np.where(mask)
    bflag = np.zeros(ix.size, dtype=bool)
    nx, ny = mask.shape
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            jx = np.clip(ix + dx, 0, nx - 1)
            jy = np.clip(iy + dy, 0, ny - 1)
            bflag |= ~mask[jy, jx]
    return np.stack([xs[ix[bflag]], ys[iy[bflag]]], axis=1)


def main():
    try:
        from scipy.spatial import cKDTree
        have_scipy = True
    except ImportError:
        have_scipy = False

    print("=" * 72)
    print("边界原语完整性检验：网格边界格点 -> 弧边界点集最近距离")
    print("=" * 72)
    for a in cm.TARGETS:
        cells = grid_boundary_cells(a)
        pts, _, _ = boundary_points(cm.TARGETS[a])
        if have_scipy:
            tree = cKDTree(pts)
            d, _ = tree.query(cells, k=1)
        else:
            CH = 4000
            d = np.empty(len(cells))
            for i in range(0, len(cells), CH):
                blk = cells[i:i + CH]
                d[i:i + CH] = np.hypot(
                    blk[:, 0, None] - pts[None, :, 0],
                    blk[:, 1, None] - pts[None, :, 1]).min(axis=1)
        j = int(d.argmax())
        print(f"\n{a}: 网格边界格点 {len(cells):,} 个, 弧边界点 {len(pts):,} 个")
        print(f"  gap: max = {d.max():.3f} m | p99 = "
              f"{np.percentile(d, 99):.3f} m | 中位 = "
              f"{np.median(d):.3f} m")
        print(f"  最大 gap 格点: ({cells[j, 0]:.2f}, {cells[j, 1]:.2f}) "
              f"距弧边界 {d[j]:.3f} m")
        if d.max() > 0.25:
            print("  *** 存在显著空洞：该处边界类型可能未被原语覆盖 ***")
        else:
            print("  ✓ 无显著空洞（<= 0.25 m）")


if __name__ == "__main__":
    main()
