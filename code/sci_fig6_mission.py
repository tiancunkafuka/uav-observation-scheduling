# -*- coding: utf-8 -*-
"""
sci_fig6_mission.py — 任务级图：认证 10.3521 s 调度叠加在场地图上
（车辆初始位→站位路径、双视线、观测配对、观测开始时刻）。
输出 figs/sci_fig6_mission.{png,pdf}。
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import common as cm
import plot_style

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "..", "figs")
plot_style.setup()
C = plot_style.C
ROLE = plot_style.ROLE

ST = {("V3", "T1"): (15.0431, 87.0794), ("V3", "T3"): (16.7656, 88.6589),
      ("V5", "T1"): (50.0, 93.0), ("V1", "T3"): (15.0, 14.0),
      ("V2", "T2"): (72.7, 1.5), ("V4", "T2"): (88.1, 70.8)}
OBS = {"T1": 1.5325, "T2": 10.2001, "T3": 10.3521}
TCOL = {"T1": C["slot2"], "T2": C["slot7"], "T3": C["slot8"]}


def main():
    fig, ax = plt.subplots(figsize=(5.51, 5.5))
    plot_style.draw_field(ax)
    # 建筑名称/高度
    for name, x1, x2, y1, y2, h in cm.BUILDINGS:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.8, f"{name} (h={h})",
                ha="center", va="bottom", fontsize=6.5, color=C["muted"])
    # 目标（预警）
    for a, (tx, ty, H) in cm.TARGETS.items():
        ax.plot(tx, ty, "s", ms=8, mfc=TCOL[a], mec="white", mew=1.0,
                zorder=5)
        ax.annotate(f"{a}\n(H={H})", (tx, ty), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color=C["ink"], zorder=5,
                    bbox=dict(facecolor=C["surface"], edgecolor="none",
                              pad=0.8))
    # 站位标签偏移（避免互相压叠/掉到场外）：(v,a) -> (dx, dy) 点
    OFFS = {("V3", "T1"): (-36, 2), ("V3", "T3"): (6, -12),
            ("V5", "T1"): (4, -11), ("V1", "T3"): (4, -11),
            ("V2", "T2"): (4, 8), ("V4", "T2"): (-42, 2)}
    # 车辆路径 v0 -> 站位（直线示意）+ 站位
    for (v, a), (sx, sy) in ST.items():
        v0 = cm.VEHICLES[v]
        ax.plot([v0[0], sx], [v0[1], sy], "-", lw=0.8, color=C["muted"],
                alpha=0.7, zorder=3)
        ax.plot(sx, sy, "o", ms=7, mfc=TCOL[a], mec="white", mew=0.8,
                zorder=6)
        ax.annotate(f"{v}@{a}", (sx, sy), textcoords="offset points",
                    xytext=OFFS[(v, a)], fontsize=7, color=C["ink2"],
                    zorder=6,
                    bbox=dict(facecolor=C["surface"], edgecolor="none",
                              pad=0.8))
    # 视线（虚线）
    for (v, a), (sx, sy) in ST.items():
        tx, ty, _ = cm.TARGETS[a]
        ax.plot([sx, tx], [sy, ty], "--", lw=0.9, color=TCOL[a], alpha=0.55,
                zorder=4)
    # V3 双班车转移
    ax.plot([ST[("V3", "T1")][0], ST[("V3", "T3")][0]],
            [ST[("V3", "T1")][1], ST[("V3", "T3")][1]],
            "-", lw=1.4, color=C["ink"], zorder=4)
    ax.annotate("V3: T1→T3", ST[("V3", "T3")], textcoords="offset points",
                xytext=(6, 8), fontsize=7.5, color=C["ink"], zorder=7,
                bbox=dict(facecolor=C["surface"], edgecolor="none",
                          pad=0.8))
    # 观测开始时刻注记
    ax.text(0.02, 0.985,
            "obs starts: T1 1.53 s · T2 10.20 s · T3 10.35 s (makespan)",
            transform=ax.transAxes, fontsize=8, color=C["ink2"], va="top")
    ax.set_title("Certified schedule (10.3521 s): stations, pairings, LOS",
                 fontsize=9)
    out = os.path.join(FIGDIR, "sci_fig5_mission.png")
    fig.savefig(out, dpi=600, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
