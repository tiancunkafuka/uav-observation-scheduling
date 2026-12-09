# -*- coding: utf-8 -*-
"""
sci_fig2_pipeline.py — SCI 篇总流程图（Boundary-Arc 证书完整流水线）。

按最终尺寸出图：正文图宽 14 cm = 5.51 in（MDPI 全宽），不再二次缩放。
八个阶段 + 认知状态色带：解析（绿）/ 求解器钉扎（蓝）/ 经验（橙）。
输出 figs/sci_fig2_pipeline.{png,pdf}（600 dpi + 矢量）。
"""
import os

import matplotlib.pyplot as plt

import plot_style

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "..", "figs")

plot_style.setup()
C = plot_style.C

ANALYTIC = C["slot3"]       # green
PINNED = C["slot1"]         # blue
EMPIRICAL = C["slot2"]      # orange
NEUTRAL = C["muted"]

# (title, subtitle, status)；subtitle 控制在一行内（5.1 in 宽 @ 7.2pt ≈ 100 字符）
STAGES = [
    ("Environment model",
     "100×100 m field, 5 buildings, 5 vehicles, 3 targets (Section 3)",
     "neutral"),
    ("Boundary-arc compression",
     "Thm 1: single/final-task stations on {$x^0$} $\\cup$ $\\partial\\Omega_a$; "
     "candidates cut 76–112×",
     "analytic"),
    ("Certified pointing tables",
     "Cor 1: 1-D branch-and-bound on the arcs — $p(v,a)$ certified to "
     "$2\\times10^{-4}$ s",
     "pinned"),
    ("Structural enumeration",
     "360 double-shift structures; LB4 prunes 216 "
     "($\\geq$ incumbent + 0.5 s, analytic)",
     "analytic"),
    ("Continuous multi-start search",
     "144 structures, coordinate descent — incumbent 10.3521 s, "
     "simulator zero-error",
     "empirical"),
    ("Grid-pinned verification",
     "3 structures ≤0.25 s; CP-SAT on ±0.25 m @0.05 m windows → 10.3495 s",
     "pinned"),
    ("Lipschitz transfer to continuous space",
     "per-station $L$ = 0.585–0.662 s/m, slack 98 ms → in-window 10.251 s",
     "analytic"),
    ("Layered certificate",
     "216 analytic + 3 grid-pinned + 141 empirical (0.25 s margin = 2.5× slack)",
     "output"),
]

STATUS_COLOR = {"neutral": NEUTRAL, "analytic": ANALYTIC, "pinned": PINNED,
                "empirical": EMPIRICAL, "output": C["ink"]}


def draw_box(ax, x0, y0, w, h, title, subtitle, status, tsize=9.0, ssize=7.0):
    from matplotlib.patches import FancyBboxPatch
    col = STATUS_COLOR[status]
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                boxstyle="round,pad=0.012,rounding_size=0.035",
                                linewidth=0.9, edgecolor=col,
                                facecolor="white", zorder=2))
    ax.add_patch(FancyBboxPatch((x0, y0), 0.075, h,
                                boxstyle="round,pad=0.012,rounding_size=0.035",
                                linewidth=0, edgecolor="none",
                                facecolor=col, zorder=2))
    ax.text(x0 + 0.15, y0 + h - 0.105, title, ha="left", va="center",
            fontsize=tsize, weight="bold", color=C["ink"], zorder=3)
    ax.text(x0 + 0.15, y0 + 0.075, subtitle, ha="left", va="center",
            fontsize=ssize, color=C["ink2"], zorder=3)


def main():
    # 最终尺寸：正文 14 cm 宽
    W = 6.51
    bw, bh = 6.30, 0.44
    x0 = (W - bw) / 2
    gap = 0.095
    n = len(STAGES)
    legend_h = 0.34
    top = 0.25
    H = top + n * bh + (n - 1) * gap + legend_h
    fig, ax = plt.subplots(figsize=(W, H))
    ys = [H - top - bh - i * (bh + gap) for i in range(n)]
    for (title, sub, status), y in zip(STAGES, ys):
        draw_box(ax, x0, y, bw, bh, title, sub, status)
        if y > ys[-1]:
            ax.annotate("", xy=(x0 + bw / 2, y - 0.005),
                        xytext=(x0 + bw / 2, y - gap + 0.005),
                        arrowprops=dict(arrowstyle="-|>", lw=1.0,
                                        color=C["muted"]), zorder=1)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # 坐标轴宽度(英寸)与数据宽度(0..W)的换算比,用于把实测文字宽度
    # 换算成数据坐标增量(2026-12-09 修复:旧版把英寸直接当数据坐标加,
    # 比例不是 1:1,导致图例三项间距被系统性算小、文字互撞)
    ax_w_in = ax.get_window_extent(renderer=renderer).width / fig.dpi
    ly = 0.10
    items = [("analytic", "analytic (Thm 1 / LB4 / Lipschitz)"),
             ("pinned", "solver-certified (Cor 1, CP-SAT)"),
             ("empirical", "empirical (multi-start)")]
    lx = x0 + 0.02
    for status, label in items:
        ax.add_patch(plt.Rectangle((lx, ly), 0.13, 0.13,
                                   facecolor=STATUS_COLOR[status],
                                   edgecolor="none", zorder=2))
        t = ax.text(lx + 0.20, ly + 0.065, label, ha="left", va="center",
                    fontsize=7.0, color=C["ink2"], zorder=3)
        w_in = t.get_window_extent(renderer=renderer).width / fig.dpi
        w_data = w_in * (W / ax_w_in)
        lx = lx + 0.20 + w_data + 0.30
    out = os.path.join(FIGDIR, "sci_fig2_pipeline.png")
    fig.savefig(out, dpi=600, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
