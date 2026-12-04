# -*- coding: utf-8 -*-
"""
sci_fig4_compression.py — 图 4：候选空间压缩对比（评审修改 R6 配套图）。

每预警候选规模（对数轴）：
  ① 完整可观测 0.1 m 网格（v2 掩码，2026-11-25 用当前几何重生成）
  ② 0.1 m 网格边界格点（8 邻域内含不可观测点的可观测格点）
  ③ 边界弧点集（0.05 m 采样 + 0.002 m 细化窗口；实际计算口径）

叙事：边界限制把候选压缩到 ~1%；弧把该 1D 集合连续化（掠射点可达），
而 CP-SAT 行（种子邻域 53/22/39）进一步说明证书空间的规模。
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import common as cm
import plot_style as ps
from sci_boundary_arc import boundary_points

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "..", "figs")
RESDIR = os.path.join(HERE, "..", "results")


def main():
    ps.setup()
    tgts = ["T1", "T2", "T3"]
    full, bound, arc = [], [], []
    for a in tgts:
        d = np.load(os.path.join(RESDIR, f"q1_grid_{a}_v2.npz"))
        m = d["mask"]
        inner = m[1:-1, 1:-1]
        nb_all = (m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
                  & m[:-2, :-2] & m[:-2, 2:] & m[2:, :-2] & m[2:, 2:])
        full.append(int(m.sum()))
        bound.append(int((inner & ~nb_all).sum()))
        pts, _, _ = boundary_points(cm.TARGETS[a])
        arc.append(len(pts))

    x = np.arange(3)
    w = 0.26
    fig, ax = plt.subplots(figsize=(5.51, 2.9))
    ax.bar(x - w, full, w, color=ps.C["seq300"],
           label="full observable grid\n(0.1 m)")
    ax.bar(x, bound, w, color=ps.C["seq700"],
           label="boundary cells\n(0.1 m)")
    ax.bar(x + w, arc, w, color=ps.C["slot1"],
           label="boundary-arc points\n(0.05 m sampling)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(tgts)
    ax.set_ylabel("candidate count (log)")
    ax.set_xlabel("alert")
    ax.legend(fontsize=7, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=3, columnspacing=0.9)
    ratio = [f / b for f, b in zip(full, bound)]
    for i in x:
        ax.text(i - w, full[i] * 1.12, f"{full[i]:,}", ha="center",
                va="bottom", fontsize=7, rotation=90)
        ax.text(i, bound[i] * 1.12, f"{bound[i]:,}", ha="center",
                va="bottom", fontsize=7, rotation=90)
        ax.text(i + w, arc[i] * 1.12, f"{arc[i]:,}", ha="center",
                va="bottom", fontsize=7, rotation=90)
        # 压缩比标在边界柱顶内侧（白字，避免黑字压在深色柱上）
        ax.text(i, bound[i] * 0.72, f"×{ratio[i]:.1f}", ha="center",
                va="center", fontsize=7.5, color="white",
                fontweight="bold", zorder=4)
    ax.set_ylim(3e3, 3.0e6)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "sci_fig4_compression.png")
    fig.savefig(out, dpi=600, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    print(f"saved {out}")
    print(f"counts: full={full} bound={bound} arc={arc}")
    print(f"compression: grid->boundary = "
          f"{[round(f/b, 1) for f, b in zip(full, bound)]}x; "
          f"grid->arc = {[round(f/a, 1) for f, a in zip(full, arc)]}x")


if __name__ == "__main__":
    main()
