# -*- coding: utf-8 -*-
"""
sci_fig5_convergence.py — 图 3：多起点必要性收敛曲线。

paper 起点（论文最优站位）卡在 10.3702 s 盆地局部极小；arc 起点
（弧上 argmin）逃出盆地收敛到 10.3545 s。重跑带评估历史的两条轨迹
（原生成脚本丢失，此脚本重建，2026-11-25）。
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import common as cm
import plot_style as ps
from sci_cont_sched import (CONFIG, PAPER_STATIONS, DistCache,
                            eval_config, local_search)
from sci_boundary_arc import p_arc_single

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "..", "figs")


def main():
    ps.setup()
    dc = DistCache()

    st_paper = {k: np.asarray(v, float) for k, v in PAPER_STATIONS.items()}
    st_arc = {}
    for v, seq in CONFIG["tasks"].items():
        v0 = cm.VINIT[cm.VNAMES.index(v)]
        for a in seq:
            p, kinds, argpts = p_arc_single(v0, cm.TARGETS[a])
            if len(argpts):
                st_arc[(v, a)] = np.asarray(argpts[0], float)

    # 第三个起点：旧论文离网格种子（sci_reseed_rescue.json，10.3521 盆地）
    import json as _json
    st_seed = None
    try:
        with open(os.path.join(HERE, "..", "results", "sci_reseed_rescue.json"),
                  encoding="utf-8") as f:
            _d = _json.load(f)
        st_seed = {tuple(k.split("->")): np.asarray(v, float)
                   for k, v in _d["final_stations"].items()}
    except Exception:
        st_seed = None

    fig, ax = plt.subplots(figsize=(5.51, 2.7))
    traces = [("paper start", st_paper, ps.C["slot2"]),
              ("arc-argmin start", st_arc, ps.C["slot1"])]
    if st_seed is not None:
        traces.append(("off-grid seed start", st_seed, ps.C["slot3"]))
    for name, st, color in traces:
        hist = []
        st2, m1 = local_search(st, dc, history=hist)
        hist.append((hist[-1][0], m1))
        xs = [h[0] for h in hist]
        ys = [h[1] for h in hist]
        ax.step(xs, ys, where="post", color=color, lw=1.4,
                label=f"{name}: {m1:.4f} s ({len(hist)} evals)")
        print(f"{name}: {m1:.4f} s, {len(hist)} evals")

    ax.axhline(10.3702, color=ps.C["muted"], ls="--", lw=0.9)
    xmax = ax.get_xlim()[1]
    ax.text(xmax, 10.3702 + 0.006, "grid certificate 10.3702 s",
            fontsize=7, color=ps.C["muted"], ha="right",
            bbox=dict(facecolor=ps.C["surface"], edgecolor="none", pad=1.2))
    ax.axhline(10.3545, color=ps.C["ink2"], ls=":", lw=0.9)
    ax.text(xmax, 10.3545 - 0.007, "10.3545 s (arc-start basin, superseded)",
            fontsize=7, color=ps.C["ink2"], ha="right",
            bbox=dict(facecolor=ps.C["surface"], edgecolor="none", pad=1.2))
    ax.axhline(10.3521, color=ps.C["slot3"], ls=":", lw=0.9)
    ax.text(xmax, 10.3521 - 0.007, "10.3521 s (off-grid seed)",
            fontsize=7, color=ps.C["slot3"], ha="right",
            bbox=dict(facecolor=ps.C["surface"], edgecolor="none", pad=1.2))
    ax.set_xlabel("evaluations")
    ax.set_ylabel("makespan (s)")
    ax.set_ylim(10.335, 10.90)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    out = os.path.join(FIGDIR, "sci_fig5_convergence.png")
    fig.savefig(out, dpi=600, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
