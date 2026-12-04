# -*- coding: utf-8 -*-
"""
sci_figs.py — SCI 篇论文图（复用竞赛 plot_style 的验证调色板）。

  fig1: T1 可观测域 + 五类边界原语分解（仰角圆/角点射线/顶部掠射段/
        净空偏移/场地边缘）+ 弧上最优站位标注
  fig2: 360 结构 LB4 分布（认证口径：真实 τ_min）+ 剪枝/评估分色 +
        最优 10.3521 与剪枝阈值 best+0.5 标注
"""
import os

import numpy as np

import common as cm
import plot_style as ps
from sci_boundary_arc import boundary_points, p_arc_single, slew_at
from sci_cont_sweep import make_configs, config_lb, load_tau_region

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "..", "figs")
RESDIR = os.path.join(HERE, "..", "results")

KIND_STYLE = {
    "elev":   dict(color=ps.C["slot1"], ls="-",  lw=1.6, label="elevation circle"),
    "ray":    dict(color=ps.C["slot2"], ls="-",  lw=1.2, label="corner tangent ray"),
    "top":    dict(color=ps.C["slot3"], ls="-",  lw=1.2, label="top-graze segment"),
    "offset": dict(color=ps.C["muted"], ls="--", lw=0.9, label="clearance offset"),
    "field":  dict(color=ps.C["muted"], ls=":",  lw=0.9, label="field boundary"),
}


def fig1_boundary_primitives():
    import matplotlib.pyplot as plt
    ps.setup()
    fig, ax = plt.subplots(figsize=(5.51, 4.9))
    tgt = cm.TARGETS["T1"]
    # 可观测域填充（0.1 m 掩码）
    from matplotlib.colors import ListedColormap
    g = np.load(os.path.join(RESDIR, "q1_grid_T1.npz"))
    xs, ys, mask = g["xs"], g["ys"], g["mask"]
    X, Y = np.meshgrid(xs, ys)
    ax.pcolormesh(X, Y, np.where(mask, 1.0, np.nan),
                  cmap=ListedColormap([ps.C["seq100"]]),
                  zorder=1, alpha=0.55, shading="auto")
    ps.draw_field(ax)
    # 车辆/中心点标签加白底（它们压在可观测域填充上）
    import matplotlib.text as mtext
    for t in ax.texts:
        if t.get_text().strip() in ("V1", "V2", "V3", "V4", "V5", "O"):
            t.set_bbox(dict(facecolor=ps.C["surface"], edgecolor="none",
                            pad=0.8))
    # 五类边界原语（保留点，按类着色）
    pts_all, kinds_all, kept = boundary_points(tgt)
    labels_done = set()
    for kind, pts in kept:
        kw = KIND_STYLE[kind]
        ax.plot(pts[:, 0], pts[:, 1], color=kw["color"], ls=kw["ls"],
                lw=kw["lw"], zorder=4,
                label=kw["label"] if kind not in labels_done else None)
        labels_done.add(kind)
    # 目标
    ax.plot(tgt[0], tgt[1], "*", ms=12, mfc=ps.C["slot8"], mec="white",
            mew=0.8, zorder=6)
    ax.annotate("T1", (tgt[0], tgt[1]), textcoords="offset points",
                xytext=(6, 6), fontsize=9, color=ps.C["ink2"],
                bbox=dict(facecolor=ps.C["surface"], edgecolor="none",
                          pad=1.2))
    # V4 -> T1 的弧上 argmin（仰角圆 r=r_min 上）
    v4 = cm.VINIT[cm.VNAMES.index("V4")]
    p, kinds, argpts = p_arc_single(v4, tgt)
    for s in argpts[:1]:
        ax.plot(s[0], s[1], "D", ms=6, mfc=ps.C["good"], mec="white",
                mew=0.8, zorder=6)
        ax.annotate(f"arc-opt p={p:.3f}s", (s[0], s[1]),
                    textcoords="offset points", xytext=(-6, -14),
                    ha="right", fontsize=8, color=ps.C["ink"],
                    bbox=dict(facecolor=ps.C["surface"], edgecolor="none",
                              pad=1.2))
    ax.legend(loc="upper center", fontsize=7.5, frameon=False,
              bbox_to_anchor=(0.5, -0.06), ncol=3, columnspacing=1.0)
    ax.set_title("Observable region $\\Omega_{T_1}$ and its boundary "
                 "decomposition")
    fig.tight_layout()
    out = os.path.join(FIGDIR, "sci_fig1_boundary.png")
    fig.savefig(out, dpi=600, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    print("saved", out)


def fig2_struct_lb():
    import matplotlib.pyplot as plt
    ps.setup()
    pmin = {}
    for a in cm.TARGETS:
        for vi, v in enumerate(cm.VNAMES):
            p, _, argpts = p_arc_single(cm.VINIT[vi], cm.TARGETS[a])
            pmin[(v, a)] = p
    tau_min = load_tau_region()
    lbs = np.array([config_lb(t, p_, pmin, tau_min)
                    for _, t, p_ in make_configs()])
    best = 10.3521
    thr = best + 0.5            # pruning threshold used by the certification
    pruned = lbs >= thr
    n_pruned, n_eval = int(pruned.sum()), int((~pruned).sum())
    print(f"fig2: pruned={n_pruned} evaluated={n_eval} "
          f"(threshold {thr:.4f} s)")
    # 双面板：左=全分布，右=评估区放大（in-set 会遮挡数据，改为并排面板）
    import matplotlib.gridspec as gspec
    fig = plt.figure(figsize=(5.51, 2.5))
    grid = gspec.GridSpec(1, 2, width_ratios=[1.6, 1.0], wspace=0.30)
    ax = fig.add_subplot(grid[0])
    axi = fig.add_subplot(grid[1])
    bins = np.linspace(np.floor(lbs.min()) - 0.1,
                       np.ceil(lbs.max()) + 0.1, 46)
    ax.hist([lbs[pruned], lbs[~pruned]], bins=bins, stacked=True,
            color=[ps.C["seq300"], ps.C["seq700"]],
            edgecolor=ps.C["surface"], linewidth=0.4, zorder=2,
            label=[f"pruned by LB4 ({n_pruned})",
                   f"evaluated ({n_eval})"])
    ytop = ax.get_ylim()[1]
    ax.axvline(best, color=ps.C["slot8"], lw=1.4, ls="--", zorder=3)
    ax.annotate(f"certified optimum {best:.4f} s", (best, 0.90 * ytop),
                textcoords="offset points", xytext=(6, 0), fontsize=8,
                color=ps.C["ink"],
                bbox=dict(facecolor=ps.C["surface"], edgecolor="none",
                          pad=1.2))
    ax.axvline(thr, color=ps.C["slot2"], lw=1.2, ls=":", zorder=3)
    ax.annotate(f"pruning threshold\n{thr:.4f} s (best + 0.5)",
                (thr, 0.60 * ytop),
                textcoords="offset points", xytext=(6, 0), fontsize=8,
                color=ps.C["slot2"],
                bbox=dict(facecolor=ps.C["surface"], edgecolor="none",
                          pad=1.2))
    ax.set_xlabel("structural lower bound LB4 (s)")
    ax.set_ylabel("configurations")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    # 右面板：评估区放大
    axi.hist(lbs[~pruned], bins=np.linspace(lbs[~pruned].min() - 0.02,
             thr + 0.02, 21), color=ps.C["seq700"],
             edgecolor=ps.C["surface"], linewidth=0.4)
    axi.axvline(best, color=ps.C["slot8"], lw=1.2, ls="--")
    axi.axvline(thr, color=ps.C["slot2"], lw=1.0, ls=":")
    axi.set_xlim(lbs[~pruned].min() - 0.05, thr + 0.05)
    axi.set_xlabel("LB4 (s), evaluated", fontsize=7)
    axi.set_ylabel("configurations", fontsize=7)
    axi.tick_params(labelsize=6.5)
    ax.text(0.02, 0.93, "(a)", transform=ax.transAxes, fontsize=9,
            fontweight="bold",
            bbox=dict(facecolor=ps.C["surface"], edgecolor="none", pad=0.8))
    axi.text(0.05, 0.93, "(b)", transform=axi.transAxes, fontsize=9,
             fontweight="bold",
             bbox=dict(facecolor=ps.C["surface"], edgecolor="none", pad=0.8))
    fig.tight_layout()
    out = os.path.join(FIGDIR, "sci_fig3_struct_lb.png")
    fig.savefig(out, dpi=600, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    fig1_boundary_primitives()
    fig2_struct_lb()
